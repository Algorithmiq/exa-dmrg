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

"""Analytic nuclear gradients for ``UCASSCF``, which PySCF does not have.

Opt-in, not installed as ``mc.nuc_grad_method()``::

    from exa_dmrg.pyscf.ucasscf_grad import Gradients

    de = Gradients(mc).kernel()

The gradient asks the fcisolver only for ``make_rdm12s``, so it works with `DMRGCI` and with
PySCF's own FCI. It assumes the orbitals are stationary; ``kernel`` warns when the orbital
gradient says they are not. The two-electron term uses the dense AO two-particle density, so
the AO count is capped at `MAX_NAO`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from pyscf import ao2mo, lib
from pyscf.grad import uhf as uhf_grad
from pyscf.lib import logger
from pyscf.scf import hf

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .fcisolver import CASObject

__all__ = ["MAX_NAO", "Gradients", "orb_grad_blocks", "reconstruct_energy"]

Pair = tuple[np.ndarray, np.ndarray]

# The dense AO two-particle density is nao**4 doubles: 104 MB at 60.
MAX_NAO = 60


def _check_supported(mc: CASObject) -> None:
    """Raises `NotImplementedError` for frozen orbitals, a DF or KS reference, or ``nao > MAX_NAO``.

    No ROHF check: PySCF converts an ROHF reference to UHF before ``mc._scf`` is set.
    """
    if getattr(mc, "frozen", None) is not None:
        raise NotImplementedError("UCASSCF gradients with frozen orbitals")
    if getattr(mc._scf, "with_df", None) or getattr(mc, "_scf_df_source", False):
        raise NotImplementedError("UCASSCF gradients with density-fitted UHF orbitals")
    if isinstance(mc._scf, hf.KohnShamDFT):
        raise NotImplementedError("UCASSCF gradients with KS orbitals")
    nao = mc.mol.nao_nr()
    if nao > MAX_NAO:
        raise NotImplementedError(
            "UCASSCF gradients: nao = %d exceeds MAX_NAO = %d" % (nao, MAX_NAO)
        )


def _spin_slices(mc: CASObject) -> tuple[tuple[int, int], tuple[int, int]]:
    """``(ncore, nocc)`` per spin; the two spins may differ."""
    ncore = tuple(mc.ncore)
    return ncore, (ncore[0] + mc.ncas, ncore[1] + mc.ncas)


def _mo_blocks(mc: CASObject, mo_coeff: Pair) -> tuple[Pair, Pair]:
    """Core and active MO coefficients per spin."""
    ncore, nocc = _spin_slices(mc)
    mo_core = (mo_coeff[0][:, : ncore[0]], mo_coeff[1][:, : ncore[1]])
    mo_cas = (mo_coeff[0][:, ncore[0] : nocc[0]], mo_coeff[1][:, ncore[1] : nocc[1]])
    return mo_core, mo_cas


def densities(mc: CASObject, mo_coeff: Pair, casdm1s: Pair) -> tuple[Pair, Pair]:
    """AO core and active 1-particle densities per spin.

    Args:
        mc: the ``UCASSCF`` object.
        mo_coeff: ``(mo_a, mo_b)``.
        casdm1s: the active-space ``(dm1a, dm1b)``.

    Returns:
        ``(dm_core, dm_cas)``, each a pair over spin.
    """
    mo_core, mo_cas = _mo_blocks(mc, mo_coeff)
    dm_core = (mo_core[0] @ mo_core[0].T, mo_core[1] @ mo_core[1].T)
    dm_cas = (
        mo_cas[0] @ casdm1s[0] @ mo_cas[0].T,
        mo_cas[1] @ casdm1s[1] @ mo_cas[1].T,
    )
    return dm_core, dm_cas


def _hcore(mc: CASObject) -> Pair:
    """``(h_a, h_b)``. ``UCASCI.get_hcore`` returns a pair, the restricted classes one matrix."""
    h1 = mc.get_hcore()
    if isinstance(h1, (tuple, list)) or np.asarray(h1).ndim == 3:
        return h1[0], h1[1]
    return h1, h1


def _fock_c_a(mc: CASObject, dm_core: Pair, dm_cas: Pair) -> tuple[Pair, Pair]:
    """Inactive and active AO Fock matrices per spin: J over both spins, K over one."""
    vj, vk = mc._scf.get_jk(mc.mol, [dm_core[0], dm_core[1], dm_cas[0], dm_cas[1]])
    j_c = vj[0] + vj[1]
    j_a = vj[2] + vj[3]
    h1 = _hcore(mc)
    f_c = tuple(h1[s] + j_c - vk[s] for s in (0, 1))
    f_a = tuple(j_a - vk[2 + s] for s in (0, 1))
    return f_c, f_a


def gen_fock(
    mc: CASObject,
    mo_coeff: Pair,
    casdm1s: Pair,
    casdm2s: tuple[np.ndarray, np.ndarray, np.ndarray],
    f_c: Pair | None = None,
    f_a: Pair | None = None,
) -> Pair:
    """Generalized Fock matrix per spin, ``(nmo, nmo)``, with zero virtual columns.

    Args:
        mc: the ``UCASSCF`` object.
        mo_coeff: ``(mo_a, mo_b)``.
        casdm1s: ``(dm1a, dm1b)`` from ``make_rdm12s``.
        casdm2s: ``(dm2aa, dm2ab, dm2bb)`` from ``make_rdm12s``.
        f_c: the inactive AO Fock pair, computed if not given.
        f_a: the active AO Fock pair, computed if not given.

    Returns:
        ``(F_a, F_b)``.
    """
    ncore, nocc = _spin_slices(mc)
    ncas = mc.ncas
    mo_core, mo_cas = _mo_blocks(mc, mo_coeff)
    if f_c is None or f_a is None:
        f_c, f_a = _fock_c_a(mc, *densities(mc, mo_coeff, casdm1s))

    # dm2ab[t,u,v,w] has (t,u) alpha and (v,w) beta, so the beta-alpha block is its pair transpose.
    dm2aa, dm2ab, dm2bb = casdm2s
    gamma2 = ((dm2aa, dm2ab), (dm2ab.transpose(2, 3, 0, 1), dm2bb))

    fock = []
    for s in (0, 1):
        nmo = mo_coeff[s].shape[1]
        F = np.zeros((nmo, nmo))
        F[:, : ncore[s]] = mo_coeff[s].T @ (f_c[s] + f_a[s]) @ mo_core[s]
        F[:, ncore[s] : nocc[s]] = mo_coeff[s].T @ f_c[s] @ mo_cas[s] @ casdm1s[s]
        for t in (0, 1):
            # (p^s u^s | v^t w^t): for s != t the two pairs have different coefficients.
            eri = ao2mo.general(
                mc.mol, (mo_coeff[s], mo_cas[s], mo_cas[t], mo_cas[t]), compact=False
            )
            eri = eri.reshape(nmo, ncas, ncas, ncas)
            F[:, ncore[s] : nocc[s]] += lib.einsum("puvw,tuvw->pt", eri, gamma2[s][t])
        fock.append(F)
    return fock[0], fock[1]


def orb_grad_blocks(
    mc: CASObject,
    mo_coeff: Pair | None = None,
    casdm1s: Pair | None = None,
    casdm2s: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> dict[str, dict[str, float]]:
    """Largest orbital-gradient element ``|F - F^T|`` per block and spin.

    Args:
        mc: the ``UCASSCF`` object.
        mo_coeff: ``(mo_a, mo_b)``; ``mc.mo_coeff`` if not given.
        casdm1s: the active 1-RDMs; read from ``mc.fcisolver`` if not given.
        casdm2s: the active 2-RDMs, given together with ``casdm1s``.

    Returns:
        ``{"a": {...}, "b": {...}}`` with the blocks ``ca``, ``cv``, ``av`` and ``aa``
        (core, active, virtual). ``aa`` is the block ``internal_rotation`` optimizes.
    """
    if mo_coeff is None:
        mo_coeff = mc.mo_coeff
    if casdm1s is None or casdm2s is None:
        casdm1s, casdm2s = mc.fcisolver.make_rdm12s(mc.ci, mc.ncas, mc.nelecas)
    fock = gen_fock(mc, mo_coeff, casdm1s, casdm2s)
    ncore, nocc = _spin_slices(mc)

    def peak(a: np.ndarray) -> float:
        return 0.0 if a.size == 0 else float(abs(a).max())

    out = {}
    for s, tag in ((0, "a"), (1, "b")):
        g = fock[s] - fock[s].T
        nc, no = ncore[s], nocc[s]
        out[tag] = {
            "ca": peak(g[:nc, nc:no]),
            "cv": peak(g[:nc, no:]),
            "av": peak(g[nc:no, no:]),
            "aa": peak(g[nc:no, nc:no]),
        }
    return out


def energy_weighted_density(mc: CASObject, mo_coeff: Pair, fock: Pair) -> np.ndarray:
    """AO energy-weighted density, summed over spin, from the occupied block of ``F``."""
    _, nocc = _spin_slices(mc)
    dme = 0.0
    for s in (0, 1):
        occ = mo_coeff[s][:, : nocc[s]]
        g = fock[s][: nocc[s], : nocc[s]]
        dme = dme + occ @ ((g + g.T) * 0.5) @ occ.T
    return dme


def dm2_ao(
    mc: CASObject,
    mo_coeff: Pair,
    casdm1s: Pair,
    casdm2s: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    """AO two-particle density ``d[m,n,l,k]``, paired as ``(mn|lk)``, so that ``E_2 = 1/2 d.(mn|lk)``.

    Args:
        mc: the ``UCASSCF`` object.
        mo_coeff: ``(mo_a, mo_b)``.
        casdm1s: ``(dm1a, dm1b)``.
        casdm2s: ``(dm2aa, dm2ab, dm2bb)``.

    Returns:
        The ``(nao, nao, nao, nao)`` array.
    """
    _, mo_cas = _mo_blocks(mc, mo_coeff)
    dm_core, dm_cas = densities(mc, mo_coeff, casdm1s)
    dc_t = dm_core[0] + dm_core[1]
    da_t = dm_cas[0] + dm_cas[1]

    # Coulomb terms pair (mn) with (lk), exchange terms (mk) with (ln).
    d = lib.einsum("mn,lk->mnlk", dc_t, dc_t)
    d += lib.einsum("mn,lk->mnlk", dc_t, da_t) + lib.einsum("mn,lk->mnlk", da_t, dc_t)
    for s in (0, 1):
        d -= lib.einsum("mk,ln->mnlk", dm_core[s], dm_core[s])
        d -= lib.einsum("mk,ln->mnlk", dm_core[s], dm_cas[s])
        d -= lib.einsum("mk,ln->mnlk", dm_cas[s], dm_core[s])

    dm2aa, dm2ab, dm2bb = casdm2s
    ca, cb = mo_cas
    d += lib.einsum("tuvw,mt,nu,lv,kw->mnlk", dm2aa, ca, ca, ca, ca)
    d += lib.einsum("tuvw,mt,nu,lv,kw->mnlk", dm2bb, cb, cb, cb, cb)
    dab = lib.einsum("tuvw,mt,nu,lv,kw->mnlk", dm2ab, ca, ca, cb, cb)
    d += dab + dab.transpose(2, 3, 0, 1)
    return d


def _dsum(d: np.ndarray) -> np.ndarray:
    """Folds the four derivative positions of ``(mn|lk)`` onto the first, for ``int2e_ip1``.

    Makes no symmetry assumption about ``d``.
    """
    return (
        d
        + lib.einsum("nmlk->mnlk", d)
        + lib.einsum("lkmn->mnlk", d)
        + lib.einsum("lknm->mnlk", d)
    ) * 0.5


def reconstruct_energy(
    mc: CASObject,
    mo_coeff: Pair | None = None,
    casdm1s: Pair | None = None,
    casdm2s: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> float:
    """Total energy from the AO densities the gradient uses, as a check on them.

    Args:
        mc: the ``UCASSCF`` object.
        mo_coeff: ``(mo_a, mo_b)``; ``mc.mo_coeff`` if not given.
        casdm1s: the active 1-RDMs; read from ``mc.fcisolver`` if not given.
        casdm2s: the active 2-RDMs, given together with ``casdm1s``.

    Returns:
        The energy, in Hartree. It should equal ``mc.e_tot``.
    """
    if mo_coeff is None:
        mo_coeff = mc.mo_coeff
    if casdm1s is None or casdm2s is None:
        casdm1s, casdm2s = mc.fcisolver.make_rdm12s(mc.ci, mc.ncas, mc.nelecas)
    dm_core, dm_cas = densities(mc, mo_coeff, casdm1s)
    d = dm2_ao(mc, mo_coeff, casdm1s, casdm2s)
    eri = mc.mol.intor("int2e", aosym="s1")
    h1 = _hcore(mc)
    e1 = sum(np.einsum("mn,mn->", h1[s], dm_core[s] + dm_cas[s]) for s in (0, 1))
    e2 = 0.5 * np.einsum("mnlk,mnlk->", d, eri)
    return float(e1 + e2 + mc.mol.energy_nuc())


def grad_elec(
    mc_grad: Gradients,
    mo_coeff: Pair | None = None,
    ci: object = None,
    atmlst: Sequence[int] | None = None,
    verbose: int | logger.Logger | None = None,
) -> np.ndarray:
    """Electronic gradient: one-electron, two-electron and overlap (Pulay) terms.

    Args:
        mc_grad: the `Gradients` object.
        mo_coeff: ``(mo_a, mo_b)``; ``mc.mo_coeff`` if not given.
        ci: the fcisolver's state; ``mc.ci`` if not given.
        atmlst: the atoms; all if not given.
        verbose: a log level or logger.

    Returns:
        ``(len(atmlst), 3)``, in Hartree/Bohr.
    """
    mc = mc_grad.base
    _check_supported(mc)
    if mo_coeff is None:
        mo_coeff = mc.mo_coeff
    if ci is None:
        ci = mc.ci
    mol = mc_grad.mol
    log = logger.new_logger(mc_grad, verbose)
    t0 = (logger.process_clock(), logger.perf_counter())

    casdm1s, casdm2s = mc.fcisolver.make_rdm12s(ci, mc.ncas, mc.nelecas)
    dm_core, dm_cas = densities(mc, mo_coeff, casdm1s)
    f_c, f_a = _fock_c_a(mc, dm_core, dm_cas)
    fock = gen_fock(mc, mo_coeff, casdm1s, casdm2s, f_c, f_a)

    dm1 = dm_core[0] + dm_cas[0] + dm_core[1] + dm_cas[1]
    dme0 = energy_weighted_density(mc, mo_coeff, fock)
    dsum = _dsum(dm2_ao(mc, mo_coeff, casdm1s, casdm2s))

    hcore_deriv = mc_grad.hcore_generator(mol)
    s1 = mc_grad.get_ovlp(mol)
    if atmlst is None:
        atmlst = range(mol.natm)
    aoslices = mol.aoslice_by_atom()
    nao = mol.nao_nr()
    de = np.zeros((len(atmlst), 3))
    for k, ia in enumerate(atmlst):
        shl0, shl1, p0, p1 = aoslices[ia]
        de[k] += np.einsum("xij,ij->x", hcore_deriv(ia), dm1)
        # The other row block of s1 enters through the symmetry of dme0, hence the 2.
        de[k] -= np.einsum("xij,ij->x", s1[:, p0:p1], dme0[p0:p1]) * 2
        eri1 = mol.intor(
            "int2e_ip1",
            comp=3,
            aosym="s1",
            shls_slice=(shl0, shl1, 0, mol.nbas, 0, mol.nbas, 0, mol.nbas),
        )
        eri1 = eri1.reshape(3, p1 - p0, nao, nao, nao)
        de[k] -= np.einsum("xmnlk,mnlk->x", eri1, dsum[p0:p1])

    log.timer("UCASSCF nuclear gradients", *t0)
    return de


class Gradients(uhf_grad.Gradients):
    """Nuclear gradients of a ``UCASSCF`` wavefunction.

    Attributes:
        stationarity_tol: ``kernel`` warns when an orbital-gradient element exceeds it.
    """

    grad_elec = grad_elec  # ty: ignore[incompatible-method-override]  -- PySCF's CASSCF gradients take (mo_coeff, ci, atmlst)

    def __init__(self, mc: CASObject) -> None:
        """``Gradients(mc)``, ``mc`` a finished ``UCASSCF``."""
        uhf_grad.Gradients.__init__(self, mc)
        self.stationarity_tol = 1e-4

    def _check_stationary(self, log: logger.Logger) -> dict[str, dict[str, float]]:
        """Warns when the orbitals are not stationary. Returns `orb_grad_blocks`."""
        blocks = orb_grad_blocks(self.base)
        worst = max(max(v.values()) for v in blocks.values())
        if worst > self.stationarity_tol:
            log.warn(
                "UCASSCF orbitals are not stationary: max|g_orb| = %.3e > %.3e, so the gradient is "
                "wrong at about that scale.\n          alpha %s\n          beta  %s",
                worst,
                self.stationarity_tol,
                blocks["a"],
                blocks["b"],
            )
        aa = max(blocks["a"]["aa"], blocks["b"]["aa"])
        if aa > self.stationarity_tol:
            log.warn(
                "the active-active orbital gradient is %.3e; with a truncated MPS see "
                "exa_dmrg.pyscf.enable_internal_rotation",
                aa,
            )
        return blocks

    def kernel(  # ty: ignore[incompatible-method-override]  -- as grad_elec
        self,
        mo_coeff: Pair | None = None,
        ci: object = None,
        atmlst: Sequence[int] | None = None,
        verbose: int | None = None,
    ) -> np.ndarray:
        """The nuclear gradient.

        Args:
            mo_coeff: ``(mo_a, mo_b)``; ``mc.mo_coeff`` if not given.
            ci: the fcisolver's state; ``mc.ci`` if not given.
            atmlst: the atoms; all if not given.
            verbose: a log level.

        Returns:
            ``(natm, 3)``, in Hartree/Bohr.
        """
        log = logger.new_logger(self, verbose)
        if atmlst is None:
            atmlst = self.atmlst
        else:
            self.atmlst = atmlst
        if not getattr(self.base, "converged", True):
            log.warn(
                "the UCASSCF is not converged; the gradient is wrong at the scale of the residual"
            )
        self._check_stationary(log)
        de = self.grad_elec(mo_coeff, ci, atmlst, log)
        self.de = de + self.grad_nuc(atmlst=atmlst)
        if self.mol.symmetry:
            self.de = self.symmetrize(self.de, atmlst)
        self._finalize()
        return self.de

    def _finalize(self) -> None:
        if self.verbose >= logger.NOTE:
            logger.note(
                self,
                "--------------- %s gradients ---------------",
                self.base.__class__.__name__,
            )
            self._write(self.mol, self.de, self.atmlst)
            logger.note(self, "----------------------------------------------")


Grad = Gradients
