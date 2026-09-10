#!/usr/bin/env python
"""The CI starting guess: a CI wavefunction -> the isometry chain ``Dmrg.trial_mps`` takes.

`ci_to_mps` does the conversion and imports no pyscf; this is the layer above it that does —
running (U)CISD on the active-space Hamiltonian, and recognizing the forms a caller may hand
in as ``DMRGCI.ci_guess`` / PySCF's ``ci0``. Split out of ``gpu_dmrg_scf`` because none of it
is part of the fcisolver contract.

Five forms, one internal currency: everything except an already-built chain is funnelled
through the determinant list, so an internal CISD and a list from an external SCI solver share
every line below them, and therefore every test. See `python/README.md` and
`docs/pyscf.qmd` @sec-ciguess for the user-facing description and the measured payoff.
"""

import numpy
from pyscf import ao2mo

from ci_to_mps import ci_to_dets, cisd_dets, dets_to_chain

__all__ = ['build_trial', 'looks_like_ci_guess']


# ------------------------------------------------------------------ form recognition

def _looks_like_chain(x):
    """``[(C, block_qn, kept_qn), ...]`` — what `Dmrg.export_mps` returns and `trial_mps` takes."""
    if not isinstance(x, (list, tuple)) or not len(x):
        return False
    e = x[0]
    return (isinstance(e, (list, tuple)) and len(e) == 3 and numpy.ndim(e[0]) == 2
            and isinstance(e[1], (list, tuple)))


def _looks_like_dets(x):
    """A determinant list in either encoding `ci_to_mps.as_dets` takes.

    The ``(occ, coeff)`` test comes first because an occupation pair is also a length-2
    sequence.
    """
    if isinstance(x, tuple) and len(x) == 2 and getattr(x[0], 'ndim', None) == 2:
        return numpy.ndim(x[1]) == 1                      # (occ, coeff)
    if not isinstance(x, (list, tuple)) or not len(x):
        return False
    e = x[0]
    return (isinstance(e, (list, tuple)) and len(e) == 2
            and isinstance(e[0], (list, tuple)) and len(e[0]) == 2
            and numpy.isscalar(e[1]))


def looks_like_ci_guess(x):
    """Is ``x`` something `build_trial` can use?

    Applied to PySCF's ``ci0`` only, never to the ``ci_guess`` attribute: an explicit attribute
    is user intent and may fail loudly, while ``ci0`` is whatever CASSCF hands back — for this
    solver, an opaque integer token. Anything unrecognized there must be ignored rather than
    rejected, or ``ci_guess`` would be unusable underneath CASSCF.
    """
    if x is None:
        return False
    if isinstance(x, str) or hasattr(x, '_strs'):      # policy name, or a PySCF SCIvector
        return True
    if isinstance(x, numpy.ndarray):
        return x.ndim >= 2
    return _looks_like_chain(x) or _looks_like_dets(x)


# ------------------------------------------------------------------- the internal CISD

def _cas_mean_field(h, g, norb, nelec):
    """A PySCF mean-field carrying the ACTIVE-SPACE Hamiltonian, in the SITE orbital basis.

    Same idiom as ``pyscf.tools.fcidump.to_scf`` — an empty ``Mole`` with ``get_hcore`` /
    ``get_ovlp`` / ``_eri`` overridden — and never iterated: ``mo_coeff`` stays the identity,
    because the MPS sites ARE the active orbitals and a CISD in any rotated basis would
    describe different sites. The reference is therefore the aufbau occupation of the incoming
    orbital order, which is why the caller must build this BEFORE any Fiedler permutation and
    permute the determinants afterwards.

    Unrestricted integrals go through a DOUBLED AO space: block A holds the α orbitals, block B
    the β ones, and the AO ERI is zero except ``AAAA = g_aa``, ``BBBB = g_bb``, ``AABB = g_ab``
    and its transpose. That gives UCISD every block it asks for (``ovov`` → AAAA, ``ovOV`` →
    AABB, ``OVOV`` → BBBB) while the αβ *exchange* block it must never see is structurally
    absent rather than merely unused. 8-fold symmetry survives, so ``restore(8)`` accepts it; it
    costs 16× the ERI storage, megabytes for an active space.
    """
    from pyscf import gto, scf
    na, nb = nelec
    unrestricted = isinstance(h, tuple)
    nao = 2 * norb if unrestricted else norb

    mol = gto.M(verbose=0)
    mol.nelectron = na + nb
    mol.spin = na - nb
    mol.nao = nao
    mol.incore_anyway = True

    eye = numpy.eye(norb)
    if unrestricted:
        n = norb
        hcore = numpy.zeros((nao, nao))
        hcore[:n, :n], hcore[n:, n:] = h
        gaa, gab, gbb = g
        aoeri = numpy.zeros((nao,) * 4)
        aoeri[:n, :n, :n, :n] = gaa
        aoeri[n:, n:, n:, n:] = gbb
        aoeri[:n, :n, n:, n:] = gab
        aoeri[n:, n:, :n, :n] = gab.transpose(2, 3, 0, 1)
        mo = numpy.array([numpy.vstack([eye, numpy.zeros((n, n))]),
                          numpy.vstack([numpy.zeros((n, n)), eye])])
    else:
        hcore = numpy.asarray(h)
        aoeri = numpy.asarray(g)
        mo = numpy.array([eye, eye])

    mf = scf.RHF(mol) if (na == nb and not unrestricted) else scf.UHF(mol)
    mf.get_hcore = lambda *args: hcore
    mf.get_ovlp = lambda *args: numpy.eye(nao)
    mf._eri = ao2mo.restore(8, aoeri, nao)
    mf.converged = True

    if isinstance(mf, scf.uhf.UHF):
        mf.mo_coeff = mo
        mf.mo_occ = numpy.array([[1.0] * na + [0.0] * (norb - na),
                                 [1.0] * nb + [0.0] * (norb - nb)])
        fock = mf.get_fock()
        mf.mo_energy = numpy.array([numpy.diag(c.T @ f @ c) for c, f in zip(mo, fock)])
    else:
        mf.mo_coeff = eye
        mf.mo_occ = numpy.array([2.0] * na + [0.0] * (norb - na))
        mf.mo_energy = numpy.diag(mf.get_fock())
    # Never iterated, so e_tot is unset and CISD reports `mf.e_tot + e_corr` — the determinants
    # would be right and the energy short by the whole reference energy.
    mf.e_tot = mf.energy_tot()
    return mf


def _cas_cisd_dets(h, g, norb, nelec, tol=1e-8, max_dets=None, log=None):
    """(U)CISD of the active-space Hamiltonian → ``[((alpha_str, beta_str), coeff), ...]``.

    The same format an external solver would hand in, so nothing downstream knows where the
    guess came from. Never materializes a dense FCI vector. The list is in the INCOMING orbital
    order; `build_trial` permutes it into chain order.
    """
    from pyscf import ci
    mf = _cas_mean_field(h, g, norb, nelec)
    myci = ci.UCISD(mf) if isinstance(mf.mo_coeff, numpy.ndarray) and mf.mo_coeff.ndim == 3 \
        else ci.CISD(mf)
    myci.verbose = 0
    myci.kernel()
    dets = cisd_dets(myci, tol=tol, max_dets=max_dets)
    if log is not None:
        if not myci.converged:
            log.warn('ci_guess = cisd: the internal CISD did not converge; the trial from it '
                     'anyway, but the guess may be poor')
        # The aufbau reference is an assumption about the incoming orbital order, so measure it
        # rather than trust it.
        ref = abs(dets[0][1]) if dets else 0.0
        log.debug('ci_guess = cisd: E = %.10f, %d determinants, |c_max| = %.4f',
                  myci.e_tot, len(dets), ref)
        if ref < 0.5:
            log.warn('ci_guess = cisd: the largest CISD amplitude is %.3f, so the aufbau '
                     'reference is not dominant in this orbital order. CISD is a poor '
                     'description here and the trial will reflect that.', ref)
    return dets


# ------------------------------------------------------------------------ the trial

def build_trial(guess, h, g, norb, nelec, Dmax, tol=1e-8, max_dets=None,
               order=None, comm=None, log=None):
    """``guess`` → an isometry chain for `Dmrg.trial_mps`, or None for ``'off'``.

    ``guess`` is ``'cisd'``, a determinant list in either encoding, a dense CI vector or
    ``SCIvector``, or an already-built chain (returned as is: it is already in SITE order and
    sector-labelled, so permuting it here would be wrong twice over).

    ``order`` is the chain permutation, and applying it is not optional — determinants name
    ORBITALS, the chain names SITES. `dets_to_chain` carries the fermionic sign with it;
    skipping it leaves every dimension correct and every site describing the wrong orbital.

    Collective when ``comm`` is given: ``guess`` is validated on every rank BEFORE anything
    rank-dependent, since a raise on rank 0 alone is a hang rather than an error.

    Returns ``(chain, ndet, discarded_weight)``; ``ndet`` is None for a pre-built chain, which
    was not converted here.
    """
    if guess is None or (isinstance(guess, str) and guess.lower() == 'off'):
        return None, None, 0.0
    if _looks_like_chain(guess):
        return list(guess), None, 0.0
    if isinstance(guess, str) and guess.lower() not in ('cisd', 'ucisd'):
        raise ValueError("ci_guess must be 'off', 'cisd', a determinant list, a dense CI "
                         "vector or an isometry chain; got %r" % guess)

    if isinstance(guess, str):
        # CISD is an iterative solve, so rank 0's is everyone's — ranks given different chains
        # build different bases, and Allreducing a partial sigma across those is silent
        # nonsense. `trial_mps` checksums the chain, and this keeps that a backstop rather than
        # the common case. The DETERMINANTS travel: a chain at M = 1000 is gigabytes.
        dets = (_cas_cisd_dets(h, g, norb, nelec, tol=tol, max_dets=max_dets, log=log)
                if comm is None or comm.Get_rank() == 0 else None)
        if comm is not None:
            dets = comm.bcast(dets, root=0)
    elif _looks_like_dets(guess):
        dets = guess if isinstance(guess, tuple) else list(guess)
    else:
        # Derived per rank rather than broadcast: a pure function of a value the caller already
        # set identically everywhere, so computing it locally keeps any error in it collective.
        dets = ci_to_dets(guess, norb, nelec, tol=tol)

    chain, disc = dets_to_chain(dets, norb, Dmax=Dmax, tol=1e-12, order=order,
                                max_dets=max_dets, min_coeff=tol)
    ndet = len(dets[1]) if isinstance(dets, tuple) else len(dets)
    return chain, ndet, disc
