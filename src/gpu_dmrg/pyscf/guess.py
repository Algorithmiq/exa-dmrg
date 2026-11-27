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

"""The CI starting guess: a CI wavefunction -> the `Mps` the solver starts a run from.

The pyscf-facing layer above `gpu_dmrg.state.ci`: runs (U)CISD on the active-space Hamiltonian and
recognizes the forms a caller may pass as ``DMRGCI.ci_guess`` / PySCF's ``ci0``.

Everything except an already-built MPS is funnelled through the determinant list, so an
internal CISD and an external SCI solver share every line below. See `docs/content/docs/pyscf.mdx`
@sec-ciguess for the user-facing description.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from pyscf import ao2mo, ci, gto, scf

from gpu_dmrg.state.ci import DetList, Dets, ci_to_dets, cisd_dets
from gpu_dmrg.state.mps import Mps

from .root_token import RootToken, is_token_list

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mpi4py.MPI import Comm
    from pyscf.lib.logger import Logger
    from pyscf.scf.hf import SCF

    from gpu_dmrg.launch import ERI, H1e

# Everything `build_trial` accepts as `ci_guess` / PySCF's `ci0` -- see `looks_like_ci_guess`.
# A raw isometry chain (a state dict) is not one of them: wrap it with `Mps.from_isometries`.
Guess = str | Dets | Mps | np.ndarray | None

__all__ = ["build_trial", "looks_like_ci_guess"]


# ------------------------------------------------------------------ form recognition


def _looks_like_isometries(x: object) -> bool:
    """A state dict -- what `Dmrg.export_isometries` returns and `trial_mps` takes."""
    return isinstance(x, dict) and "sites" in x and "bonds" in x


def _looks_like_dets(x: object) -> bool:
    """A determinant list in either encoding `state.ci.as_dets` takes.

    The ``(occ, coeff)`` test comes first because an occupation pair is also a length-2
    sequence.
    """
    if isinstance(x, tuple) and len(x) == 2 and getattr(x[0], "ndim", None) == 2:
        return np.ndim(x[1]) == 1  # (occ, coeff)
    if not isinstance(x, (list, tuple)) or not len(x):
        return False
    e = x[0]
    return (
        isinstance(e, (list, tuple))
        and len(e) == 2
        and isinstance(e[0], (list, tuple))
        and len(e[0]) == 2
        and np.isscalar(e[1])
    )


def looks_like_ci_guess(x: object) -> bool:
    """Is ``x`` something `build_trial` can use?

    Applied to PySCF's ``ci0`` only, never to the ``ci_guess`` attribute: an explicit attribute
    is user intent and may fail loudly, while ``ci0`` is whatever CASSCF hands back — for this
    solver, a `RootToken` or a list of them, which are no guess. Anything unrecognized there must
    be ignored rather than rejected, or ``ci_guess`` would be unusable underneath CASSCF.
    """
    if x is None or isinstance(x, RootToken) or is_token_list(x):
        return False
    # policy name, an Mps, a PySCF SCIvector
    if isinstance(x, (str, Mps)) or hasattr(x, "_strs"):
        return True
    if isinstance(x, np.ndarray):
        return x.ndim >= 2
    # Raw triples still count as recognized so that `build_trial` can say what to do with them.
    return _looks_like_isometries(x) or _looks_like_dets(x)


# ------------------------------------------------------------------- the internal CISD


def _cas_mean_field(h: H1e, g: ERI, norb: int, nelec: tuple[int, int]) -> SCF:
    """A PySCF mean-field carrying the ACTIVE-SPACE Hamiltonian, in the SITE orbital basis.

    ``pyscf.tools.fcidump.to_scf``'s idiom, never iterated: ``mo_coeff`` stays the identity
    because the MPS sites ARE the active orbitals. So the caller must build this BEFORE any
    Fiedler permutation and permute the determinants afterwards.

    Unrestricted integrals go through a doubled AO space — block A the alpha orbitals, block B the
    beta ones, ERI zero except ``AAAA = g_aa``, ``BBBB = g_bb``, ``AABB = g_ab`` and its
    transpose. UCISD gets every block it asks for, and the alpha-beta exchange block it must never see
    is structurally absent. Costs 16x the ERI storage: megabytes for an active space.
    """
    na, nb = nelec
    unrestricted = isinstance(h, tuple)
    nao = 2 * norb if unrestricted else norb

    mol = gto.M(verbose=0)
    mol.nelectron = na + nb
    mol.spin = na - nb
    mol.nao = nao
    mol.incore_anyway = True

    eye = np.eye(norb)
    if unrestricted:
        n = norb
        hcore = np.zeros((nao, nao))
        hcore[:n, :n], hcore[n:, n:] = h
        gaa, gab, gbb = g
        aoeri = np.zeros((nao,) * 4)
        aoeri[:n, :n, :n, :n] = gaa
        aoeri[n:, n:, n:, n:] = gbb
        aoeri[:n, :n, n:, n:] = gab
        aoeri[n:, n:, :n, :n] = gab.transpose(2, 3, 0, 1)
        mo = np.array(
            [np.vstack([eye, np.zeros((n, n))]), np.vstack([np.zeros((n, n)), eye])]
        )
    else:
        hcore = np.asarray(h)
        aoeri = np.asarray(g)
        mo = np.array([eye, eye])

    mf = scf.RHF(mol) if (na == nb and not unrestricted) else scf.UHF(mol)
    mf.get_hcore = lambda *args: hcore
    mf.get_ovlp = lambda *args: np.eye(nao)
    mf._eri = ao2mo.restore(8, aoeri, nao)
    mf.converged = True

    if isinstance(mf, scf.uhf.UHF):
        mf.mo_coeff = mo
        mf.mo_occ = np.array(
            [[1.0] * na + [0.0] * (norb - na), [1.0] * nb + [0.0] * (norb - nb)]
        )
        fock = mf.get_fock()
        mf.mo_energy = np.array([np.diag(c.T @ f @ c) for c, f in zip(mo, fock)])
    else:
        mf.mo_coeff = eye
        mf.mo_occ = np.array([2.0] * na + [0.0] * (norb - na))
        mf.mo_energy = np.diag(mf.get_fock())
    # Never iterated, so e_tot is unset and CISD reports `mf.e_tot + e_corr` — the determinants
    # would be right and the energy short by the whole reference energy.
    mf.e_tot = mf.energy_tot()
    return mf


def _cas_cisd_dets(
    h: H1e,
    g: ERI,
    norb: int,
    nelec: tuple[int, int],
    tol: float = 1e-8,
    max_dets: int | None = None,
    log: Logger | None = None,
) -> DetList:
    """(U)CISD of the active-space Hamiltonian → ``[((alpha_str, beta_str), coeff), ...]``.

    The same format an external solver would hand in, so nothing downstream knows where the
    guess came from. Never materializes a dense FCI vector. The list is in the incoming orbital
    order; `build_trial` permutes it into site order.
    """
    mf = _cas_mean_field(h, g, norb, nelec)
    myci = (
        ci.UCISD(mf)
        if isinstance(mf.mo_coeff, np.ndarray) and mf.mo_coeff.ndim == 3
        else ci.CISD(mf)
    )
    myci.verbose = 0
    myci.kernel()
    dets = cisd_dets(myci, tol=tol, max_dets=max_dets)
    if log is not None:
        if not myci.converged:
            log.warn(
                "ci_guess = cisd: the internal CISD did not converge; the trial from it "
                "anyway, but the guess may be poor"
            )
        # The aufbau reference is an assumption about the incoming orbital order, so measure it
        # rather than trust it.
        ref = abs(dets[0][1]) if dets else 0.0
        log.debug(
            "ci_guess = cisd: E = %.10f, %d determinants, |c_max| = %.4f",
            myci.e_tot,
            len(dets),
            ref,
        )
        if ref < 0.5:
            log.warn(
                "ci_guess = cisd: the largest CISD amplitude is %.3f, so the aufbau "
                "reference is not dominant in this orbital order. CISD is a poor "
                "description here and the trial will reflect that.",
                ref,
            )
    return dets


# ------------------------------------------------------------------------ the trial


def build_trial(  # noqa: C901
    guess: Guess,
    h: H1e,
    g: ERI,
    norb: int,
    nelec: tuple[int, int],
    Dmax: int | None,
    tol: float = 1e-8,
    max_dets: int | None = None,
    order: Sequence[int] | np.ndarray | None = None,
    comm: Comm | None = None,
    log: Logger | None = None,
) -> tuple[Mps | None, int | None, float]:
    """``guess`` → an `Mps` for `Dmrg.trial_mps`, or None for ``'off'``.

    ``guess`` is ``'cisd'``, a determinant list in either encoding, a dense CI vector or
    ``SCIvector``, or an `Mps` (returned as is: it is already in site order and sector-labelled,
    so permuting it here would be wrong twice over).

    ``order`` is the site permutation, and applying it is not optional — determinants name
    orbitals, an MPS names sites. `Mps.from_ci` carries the fermionic sign with it;
    skipping it leaves every dimension correct and every site describing the wrong orbital.

    ``tol`` cuts the determinants this function derives — from CISD, or from a CI vector. A
    determinant list passed in directly is kept whole, so nothing the caller chose to include
    is dropped.

    Collective when ``comm`` is given: ``guess`` is validated on every rank BEFORE anything
    rank-dependent, since a raise on rank 0 alone is a hang rather than an error. A CISD that
    fails on rank 0 is broadcast as a failure for the same reason, and every rank raises.

    Returns ``(mps, ndet, discarded_weight)``; ``ndet`` is None for a pre-built `Mps`, which was
    not converted here.
    """
    if guess is None or (isinstance(guess, str) and guess.lower() == "off"):
        return None, None, 0.0
    if isinstance(guess, Mps):
        return guess, None, 0.0
    if _looks_like_isometries(guess):
        raise TypeError(
            "ci_guess: a raw isometry chain (a state dict) is not accepted. Wrap it with "
            "Mps.from_isometries(iso, norb), which records that it is an environment basis "
            "rather than a state, or load one with Mps.load(path)."
        )
    if isinstance(guess, str) and guess.lower() not in ("cisd", "ucisd"):
        raise ValueError(
            "ci_guess must be 'off', 'cisd', a determinant list, a dense CI vector or an Mps; got %r"
            % guess
        )

    from_caller = False
    if isinstance(guess, str):
        # CISD is an iterative solve, so rank 0's is everyone's — ranks given different guesses
        # build different bases, and Allreducing a partial sigma across those is silent
        # nonsense. `trial_mps` checksums what it is given, and this keeps that a backstop
        # rather than the common case. The determinants travel: an MPS at M = 1000 is gigabytes.
        if comm is None:
            dets = _cas_cisd_dets(
                h, g, norb, nelec, tol=tol, max_dets=max_dets, log=log
            )
        else:
            # The failure has to travel too. Raising on rank 0 alone leaves every other rank
            # waiting in this bcast for a message that is never sent.
            sent = None
            if comm.Get_rank() == 0:
                try:
                    sent = (
                        None,
                        _cas_cisd_dets(
                            h, g, norb, nelec, tol=tol, max_dets=max_dets, log=log
                        ),
                    )
                except Exception as exc:  # noqa: BLE001 -- carried to every rank and raised there
                    sent = ("%s: %s" % (type(exc).__name__, exc), None)
            failure, dets = comm.bcast(sent, root=0)
            if failure is not None:
                raise RuntimeError("ci_guess: CISD failed on rank 0 (%s)" % failure)
    elif _looks_like_dets(guess):
        dets = guess if isinstance(guess, tuple) else list(guess)
        from_caller = True
    else:
        # Derived per rank rather than broadcast: a pure function of a value the caller already
        # set identically everywhere, so computing it locally keeps any error in it collective.
        # asanyarray keeps an SCIvector, and its strings, as it is.
        dets = ci_to_dets(np.asanyarray(guess), norb, nelec, tol=tol)

    # `tol` is the cut on determinants this function derived. A list the caller passed in is
    # theirs, and dropping entries below 1e-8 from it would discard coefficients they chose.
    mps = Mps.from_ci(
        dets,
        norb,
        Dmax=Dmax,
        tol=1e-12,
        order=order,
        max_dets=max_dets,
        min_coeff=0.0 if from_caller else tol,
    )
    ndet = len(dets[1]) if isinstance(dets, tuple) else len(dets)
    return mps, ndet, float(mps.meta["discarded"])
