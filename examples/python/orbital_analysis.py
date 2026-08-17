"""Reading an active space with the entanglement diagnostics — and reordering it.

`orbital_entropy()`, `spin_orbital_entropy()` and `mutual_information()` are forwarded from
the engine for two concrete jobs, and this example does both on one system.

1. WHICH ORBITALS EARN THEIR PLACE IN THE CAS. The single-orbital entropy S1_p is 0 for an
   orbital that is a plain occupied or virtual spin-orbital pair in every determinant with
   weight, and it grows with how multireference that orbital is. So the S1 profile says
   which orbitals are doing correlation work: a near-zero S1 on an *occupied* orbital means
   it stays doubly occupied and could be frozen into the core, and a near-zero S1 on a
   *virtual* one means it stays empty and could be dropped. Both shrink the active space
   without changing the answer, which is the only reliable way to make a CAS affordable.

2. WHAT ORDER TO PUT THEM IN. DMRG represents a 1D chain: the bond dimension needed at a cut
   is set by the entanglement ACROSS that cut, so putting strongly entangled orbitals far
   apart is expensive. The mutual information I_pq is exactly the pairwise entanglement, and
   the standard fix is the FIEDLER ordering — sort by the second eigenvector of the graph
   Laplacian of I, which minimizes a weighted sum of |p - q| * I_pq. Orbital order is not
   physics: permuting the orbitals leaves the FCI energy invariant, so any improvement at
   fixed `max_bond` is a pure win. This example measures that improvement.

The engine takes the orbital order as given by the integrals, so reordering means permuting
`h1e` and `eri` and re-solving — which is all `reorder()` below does.

ONE CAVEAT, and it is why this example prints the energy check first. All three quantities
describe whatever state the sweep RETAINED, and none of them has a self-check: every
structural bound they satisfy (non-negativity, `S1 <= ln 4`, MI symmetric with zero diagonal)
holds just as well on a wrong state. A trapped or mis-measured run gives a confidently wrong
entanglement picture. The energy-reconstruction invariant is the check that has teeth, so run
it before drawing conclusions from any of this.

    OMP_NUM_THREADS=4 .venv/bin/python -u examples/python/orbital_analysis.py
    OMP_NUM_THREADS=4 .venv/bin/python -u examples/python/orbital_analysis.py --bond 32
"""

import argparse

import numpy
from pyscf import ao2mo, gto, mcscf, scf

from gpu_dmrg_scf import DMRGCI

# N2 at 1.6 A: stretched enough that the pi system is genuinely multireference, so the S1
# profile has something to say. At equilibrium almost every S1 is ~0 and the picture is dull.
ATOM, BASIS, NCAS, NELECAS = 'N 0 0 0; N 0 0 1.6', '6-31g', 8, 10


def active_space_hamiltonian():
    """RHF -> the CAS integrals, once. Returns everything the engine and the checks need."""
    mol = gto.M(atom=ATOM, basis=BASIS, verbose=0)
    mf = scf.RHF(mol).run()
    mc = mcscf.CASCI(mf, NCAS, NELECAS)
    mc.verbose = 0
    h1e, ecore = mc.get_h1eff()
    return (mol, numpy.ascontiguousarray(h1e),
            numpy.ascontiguousarray(ao2mo.restore(1, mc.get_h2eff(), NCAS)),
            float(ecore), mc.nelecas)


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
    e_rec = (numpy.einsum('pq,pq->', h1e, dm1)
             + 0.5 * numpy.einsum('pqrs,pqrs->', eri, dm2) + ecore)
    return abs(e_rec - energy)


# ------------------------------------------------------------------------ Fiedler ordering

def fiedler_order(mi):
    """Orbital order from the second eigenvector of the mutual-information graph Laplacian.

    `L = D - I` with `D = diag(sum_q I_pq)`. `L` is positive semi-definite with a constant
    null vector, so the SECOND-smallest eigenvector (the Fiedler vector) is the one that
    varies smoothly across the graph; sorting orbitals by it places strongly connected pairs
    adjacently. That approximately minimizes `sum_pq I_pq * |p - q|`, which is the quantity
    controlling how much bond dimension a chain needs — the standard DMRG ordering heuristic.
    """
    mi = numpy.asarray(mi, dtype=float)
    laplacian = numpy.diag(mi.sum(axis=1)) - mi
    vals, vecs = numpy.linalg.eigh(laplacian)
    return numpy.argsort(vecs[:, 1])            # vals[0] ~ 0 with the constant eigenvector


def reorder(h1e, eri, order):
    """Permute the active orbitals. A relabelling, so the exact CI energy is unchanged —
    only the MPS approximation at finite `max_bond` sees any difference."""
    order = numpy.asarray(order, dtype=int)
    return (numpy.ascontiguousarray(h1e[numpy.ix_(order, order)]),
            numpy.ascontiguousarray(eri[numpy.ix_(order, order, order, order)]))


def cost(mi):
    """`sum_pq I_pq * |p - q|` — what the Fiedler order is trying to minimize, and the
    number to watch: a lower value means less entanglement has to cross any given cut."""
    n = len(mi)
    dist = numpy.abs(numpy.subtract.outer(numpy.arange(n), numpy.arange(n)))
    return float((numpy.asarray(mi) * dist).sum())


# ------------------------------------------------------------------------------- printing

def bar(value, largest, width=34):
    return '#' * int(round(width * value / largest)) if largest > 0 else ''


def print_s1(sol, nelecas, label):
    """S1 per spatial orbital, next to the natural occupation that explains it."""
    s1 = numpy.asarray(sol.orbital_entropy(), dtype=float)
    dm1a, dm1b = sol.make_rdm1s(None, NCAS, nelecas)
    occ = numpy.diag(dm1a) + numpy.diag(dm1b)
    print('\n  single-orbital entropy S1 (nats, bounded by ln 4 = %.4f) — %s'
          % (numpy.log(4.0), label))
    print('    orb   occ     S1       ')
    for p in range(NCAS):
        print('    %3d  %5.3f  %6.4f  %s' % (p, occ[p], s1[p], bar(s1[p], s1.max())))
    print('    total S1 = %.4f   (0 would be a single determinant)' % s1.sum())
    quiet = [p for p in range(NCAS) if s1[p] < 0.01]
    if quiet:
        print('    S1 < 0.01 at orbitals %s — near-single-reference, so a CAS without them '
              'would give nearly the same energy%s'
              % (quiet, ' (occ ~ 2 -> freeze into the core; occ ~ 0 -> drop)'))


def print_mi(mi, label):
    """The MI matrix as a heatmap. Reading it is the point: blocks of mutual dependence are
    what an orbital ordering wants adjacent, and what an active space wants to keep whole."""
    mi = numpy.asarray(mi, dtype=float)
    shades = ' .:-=+*#%@'
    top = mi.max()
    print('\n  orbital-pair mutual information I_pq — %s' % label)
    print('       ' + ''.join('%3d' % p for p in range(NCAS)))
    for p in range(NCAS):
        row = ''.join('  ' + (shades[min(int(len(shades) * mi[p, q] / top), len(shades) - 1)]
                              if top > 0 else ' ')
                      for q in range(NCAS))
        print('   %3d %s' % (p, row))
    print('    scale "%s" = 0 .. %.4f   |   sum I_pq*|p-q| = %.3f'
          % (shades.strip() or shades, top, cost(mi)))
    flat = [(mi[p, q], p, q) for p in range(NCAS) for q in range(p + 1, NCAS)]
    flat.sort(reverse=True)
    print('    strongest pairs: %s'
          % ', '.join('%d-%d (%.3f)' % (p, q, v) for v, p, q in flat[:4]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--bond', type=int, default=16,
                    help='max_bond for the ordering comparison. Keep it BELOW the exact '
                         'ceiling 4**%d = %d, or both orders are exact and the comparison '
                         'is a null.' % (NCAS // 2, 4 ** (NCAS // 2)))
    args = ap.parse_args()

    mol, h1e, eri, ecore, nelecas = active_space_hamiltonian()
    ceiling = 4 ** (NCAS // 2)
    print('%s / %s   CAS(%d,%d)   exact-CI ceiling 4**%d = %d'
          % (ATOM, BASIS, sum(nelecas), NCAS, NCAS // 2, ceiling))

    # ---- 1. a converged run, to read the diagnostics off a state worth trusting --------
    print('\n[1] reference solve at the exact ceiling (max_bond = %d), so the entanglement '
          'picture\n    is the true one rather than a truncation artefact' % ceiling)
    sol, energy, token = solve(mol, h1e, eri, ecore, nelecas, ceiling)
    resid = energy_residual(sol, token, h1e, eri, ecore, energy, nelecas)
    dw = sol.discarded_weight() or 0.0
    print('    E = %.12f   dw = %.3e   <S^2> = %.6f'
          % (energy, dw, sol.spin_square(token, NCAS, nelecas)[0]))
    print('    energy-reconstruction residual = %.2e (tolerance %.2e) -> %s'
          % (resid, max(1e-9, 50 * dw), 'OK' if resid < max(1e-9, 50 * dw) else 'FAILED'))
    print('    ^ this is the check with teeth. Every bound the entropies satisfy below also '
          'holds\n      on a wrong state, so nothing after this means anything without it.')

    print_s1(sol, nelecas, 'canonical order')
    mi = numpy.asarray(sol.mutual_information(), dtype=float)
    print_mi(mi, 'canonical order')

    # Spin-orbital resolution: same information split by spin. For a closed-shell singlet the
    # alpha and beta halves are identical, which is itself a check — they come from the two
    # separate 1-RDMs, so a difference would mean the spin blocks disagree.
    s1s = numpy.asarray(sol.spin_orbital_entropy(), dtype=float)
    print('\n  spin-orbital entropy: max |alpha - beta| = %.2e over %d orbitals '
          '(0 expected for a singlet — alpha and beta come from separate RDMs)'
          % (numpy.abs(s1s[0::2] - s1s[1::2]).max(), NCAS))
    sol.cleanup()

    # ---- 2. the ordering, and whether it buys anything --------------------------------
    order = fiedler_order(mi)
    print('\n[2] Fiedler order from that MI matrix: %s' % list(order))
    if list(order) == list(range(NCAS)) or list(order) == list(range(NCAS))[::-1]:
        print('    (identical to the canonical order up to direction — the canonical '
              'orbitals\n     are already well ordered here, so expect no gain)')
    h1e_r, eri_r = reorder(h1e, eri, order)

    print('\n    comparing at max_bond = %d, which is BELOW the ceiling so truncation is '
          'real:' % args.bond)
    rows = []
    for label, (h, g) in (('canonical', (h1e, eri)), ('Fiedler', (h1e_r, eri_r))):
        s, e, tok = solve(mol, h, g, ecore, nelecas, args.bond)
        d = s.discarded_weight() or 0.0
        c = cost(numpy.asarray(s.mutual_information(), dtype=float))
        rows.append((label, e, d, s.sweeps_done(), c))
        print('      %-10s E = %.12f   dw = %.3e   sweeps = %2d   sum I|p-q| = %.3f'
              % (label, e, d, s.sweeps_done(), c))
        s.cleanup()

    (_, e_can, dw_can, _, c_can), (_, e_fie, dw_fie, _, c_fie) = rows
    print('\n    Fiedler - canonical:  dE = %+.3e Ha   dw %.2e -> %.2e   cost %.3f -> %.3f'
          % (e_fie - e_can, dw_can, dw_fie, c_can, c_fie))
    print('    Exact CI is invariant under this permutation, so a NEGATIVE dE is a free '
          'improvement\n    and a positive one means the heuristic misfired on this case — '
          'it is a heuristic,\n    and on a system whose canonical order is already good '
          'there is nothing to win.')
    print('\n    Also worth knowing: reordering is one of the untried candidates against the '
          'trapping\n    in issue #5. It changes which fixed point the sweep finds, exactly '
          'as warmup_bond does.')


if __name__ == '__main__':
    main()
