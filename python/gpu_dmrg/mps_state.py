"""`Mps` -- a matrix product state with (N, 2Sz) bond labels, and the conversions on it.

One object instead of a `(tensors, bond_qs)` pair and a handful of free functions. Nothing here
reimplements anything: `mps_io` owns the file, `ci_to_mps` owns the CI conversion, and this is the
interface over them, so there is one code path under the gates.

    from mps_state import Mps

    Mps.from_ci(dets, norb)            a determinant list (`ci_to_mps.cisd_dets`, an SCI code)
    Mps.from_chain(chain, norb)        `Dmrg.export_mps()`'s triples
    Mps.load(path)                     a file

    mps.to_chain()                     the triples `Dmrg.seed_mps` takes
    mps.save(path)                     the block-sparse file
    mps.to_fcivec()                    a PySCF FCI-shaped array, size permitting
    mps.amplitude(occ)                 one coefficient

WHAT IT IS, AND WHETHER IT CAN BE MEASURED. `Dmrg.export_mps()` gives the environment
isometries -- sites 1..K-2, no edges, and not the retained centre. That seeds, and it saves, but
it is not a wavefunction, so `to_fcivec`/`amplitude` refuse it. The refusal is on `origin`
(`ENGINE_ENV`) rather than on the site count, because being a basis is a fact about where the
tensors came from: a hand-completed chain would pass a site count and still not be a state, and
an engine state will pass `origin` the day the centre travels with it. `is_measurable` answers
the question directly.

A complete chain carries its own quantum numbers: bond 0 is one-dimensional and holds
``(n_elec, 2Sz)``, so `n_elec` and `two_sz` are read off the state rather than passed in and
possibly wrong. A partial one takes them from the file header if they were recorded.
"""

from __future__ import annotations

import math

import numpy as np

import ci_to_mps
import mps_io

__all__ = ['CI', 'ENGINE', 'ENGINE_ENV', 'Mps']

CI = 'ci'
"""Built from a determinant list. The whole wavefunction, so it can be measured."""

ENGINE_ENV = 'engine-env'
"""`Dmrg.export_mps()`: the environment isometries, no centre and no edges. Seeds, does not
measure -- and that is a property of where it came from, not of how many sites happen to be
there, so it is recorded rather than inferred."""

ENGINE = 'engine'
"""Reserved: an engine state whose centre travels with it. Nothing produces one yet."""

# WHAT WOULD HAVE TO CHANGE for an engine chain to be measurable, since the refusal below points
# here. Two jobs, and they are not alternatives:
#
#   1. THE CENTRE, which is what makes it a state at all. `QopsSession::export_mps`
#      (src/qops/session.cpp) returns `st_.CenvBc[k]` for k = 1..K-2 and nothing else. The pieces
#      it leaves behind are all in the session already: `st_.psi0` with `st_.psi_bond` and
#      `st_.psi_fwd` (include/qops/session.hpp), site 0, and site K-1's untruncated
#      `init_renorm_block` edge. `MpsSite` would carry them and `mps_io`'s `center` slot store
#      them, so the file format does not change version. Then `from_chain` gets `origin=ENGINE`
#      and `to_fcivec` works on an engine state.
#   2. SAMPLING, which is a different problem: `to_fcivec` enumerates every (alpha, beta) string
#      pair, so it stops being possible long before DMRG does. block2 samples determinants with
#      probability |c|^2 instead. That needs amplitudes, and amplitudes need the complete chain
#      -- so it comes after (1), and it replaces enumeration rather than the missing tensors.
#
# Until (1) lands, ENGINE_ENV is what says so out loud instead of returning a plausible number.

_FCI_DIM_CAP = 100_000
"""`to_fcivec` walks the chain once per (alpha, beta) string pair. Measured: 4,900 pairs 0.13 s,
63,504 pairs 13 s -- so the cap is about half a minute. `max_dim` overrides it."""


class Mps:
    """A right-canonical MPS: site tensors ``T[l, n, r]`` plus one (N, 2Sz) table per bond.

    ``tensors`` has one entry per orbital, ``None`` where a site is absent, so ``tensors[k]`` is
    always the site index. ``bond_qs`` has ``norb + 1`` entries on the same convention.
    """

    def __init__(self, tensors, bond_qs, **meta):
        """Validates the shapes against the bond tables; extra keywords become ``meta``."""
        mps_io.check_chain(tensors, bond_qs)
        self.tensors = [None if t is None else np.ascontiguousarray(t, dtype=np.float64)
                        for t in tensors]
        self.bond_qs = [None if b is None else [(int(n), int(s)) for n, s in b] for b in bond_qs]
        self.meta = dict(meta)

    # ------------------------------------------------------------------------------- identity

    @property
    def norb(self):
        """Orbitals in the chain, present or not."""
        return len(self.tensors)

    @property
    def sites(self):
        """The site indices actually held."""
        return [k for k, t in enumerate(self.tensors) if t is not None]

    @property
    def is_complete(self):
        """All ``norb`` sites present. Necessary for measurement, not sufficient -- see `origin`."""
        return all(t is not None for t in self.tensors)

    @property
    def origin(self):
        """Where the tensors came from: `CI`, `ENGINE_ENV`, `ENGINE`, or None if unrecorded."""
        return self.meta.get('origin')

    @property
    def is_measurable(self):
        """Whether `to_fcivec`/`amplitude` will run: complete, and not an environment basis."""
        return self.is_complete and self.origin != ENGINE_ENV

    @property
    def bond_dims(self):
        """One per bond, ``None`` where the bond is absent."""
        return [None if b is None else len(b) for b in self.bond_qs]

    @property
    def max_bond(self):
        """The widest bond present."""
        return max(len(b) for b in self.bond_qs if b is not None)

    @property
    def qtot(self):
        """``(n_elec, 2Sz)`` -- off bond 0 when complete, else the header, else None."""
        if self.bond_qs[0] is not None and len(self.bond_qs[0]) == 1:
            return self.bond_qs[0][0]
        if 'n_elec' in self.meta:
            return (int(self.meta['n_elec']), int(self.meta.get('two_sz', 0)))
        return None

    @property
    def n_elec(self):
        """Electron count, or ``None`` if unknown."""
        q = self.qtot
        return None if q is None else q[0]

    @property
    def two_sz(self):
        """2Sz, or ``None`` if unknown."""
        q = self.qtot
        return None if q is None else q[1]

    @property
    def nelec(self):
        """``(na, nb)``, the pair PySCF wants."""
        q = self.qtot
        if q is None:
            return None
        n, sz = q
        if (n + sz) % 2:
            raise ValueError(f'Mps: n_elec {n} and 2Sz {sz} have different parity')
        return ((n + sz) // 2, (n - sz) // 2)

    def __repr__(self):
        """norb, quantum numbers, widest bond, and whether it is a state."""
        q = self.qtot
        what = 'complete' if self.is_complete else f'sites {self.sites[0]}..{self.sites[-1]}'
        who = '' if q is None else f', {q[0]}e 2Sz={q[1]}'
        src = '' if self.origin is None else f', {self.origin}'
        return f'<Mps norb={self.norb}{who}, max_bond={self.max_bond}, {what}{src}>'

    # --------------------------------------------------------------------------- construction

    @classmethod
    def from_chain(cls, chain, norb, **meta):
        """From `Dmrg.export_mps()`'s ``(C, block_qn, kept_qn)`` triples.

        ``origin`` defaults to ``ENGINE_ENV``, which is what blocks measurement -- pass
        ``origin=ENGINE`` only once the centre travels with the chain. Pass
        ``n_elec=``/``two_sz=`` if you want the file to record them.
        """
        tensors, bond_qs = mps_io.chain_to_tensors(chain, norb)
        meta.setdefault('origin', ENGINE_ENV)
        return cls(tensors, bond_qs, **meta)

    @classmethod
    def from_ci(cls, dets, norb, Dmax=None, tol=1e-12, **meta):  # noqa: N803  (ci_to_mps's name)
        """From a determinant list, via `ci_to_mps`: the Eq. (13) phase then the per-sector SVD.

        ``dets`` is either encoding `ci_to_mps.as_dets` accepts -- PySCF bit strings, or
        ``(occ, coeff)``. `ci_to_mps.cisd_dets` produces one from a (U)CISD without inflating a
        dense vector. The discarded weight lands in ``meta['discarded']``, and ``origin`` in
        ``CI``: this route builds the whole wavefunction, so it may be measured.
        """
        occ, coeff = ci_to_mps.ci_encoding(dets, norb)
        tensors, bond_qs, disc = ci_to_mps.dets_to_mps(occ, coeff, norb, Dmax=Dmax, tol=tol)
        meta.setdefault('origin', CI)
        return cls(tensors, bond_qs, discarded=float(disc), **meta)

    @classmethod
    def load(cls, path):
        """From a `mps_io` file."""
        tensors, bond_qs, head = mps_io.load_mps(path)
        head.pop('blocks', None)                 # the block index is the file's business
        return cls(tensors, bond_qs, **head)

    # --------------------------------------------------------------------------------- export

    def to_chain(self):
        """The ``(C, block_qn, kept_qn)`` triples `Dmrg.seed_mps` takes -- sites 1..K-2.

        Checks the last bond against `init_renorm_block`'s 4-state basis on the way out, so a
        chain that could not be seeded raises here rather than inside the engine.
        """
        return mps_io.tensors_to_chain(self.tensors, self.bond_qs)

    def save(self, path, **meta):
        """Write the block-sparse file. ``n_elec``/``two_sz`` are recorded when known, so a
        partial state does not lose them.
        """
        head = dict(self.meta)
        head.pop('norb', None)
        q = self.qtot
        if q is not None:
            head.setdefault('n_elec', q[0])
            head.setdefault('two_sz', q[1])
        head.update(meta)
        return mps_io.save_mps(path, self.tensors, self.bond_qs, norb=self.norb, **head)

    def fci_dim(self):
        """How many (alpha, beta) string pairs `to_fcivec` would walk."""
        ne = self.nelec
        if ne is None:
            return None
        return math.comb(self.norb, ne[0]) * math.comb(self.norb, ne[1])

    def to_fcivec(self, max_dim=_FCI_DIM_CAP):
        """A PySCF FCI-shaped array, for handing to `pyscf.fci` or comparing against a CI vector.

        Needs pyscf. Refuses above ``max_dim`` string pairs rather than running for minutes --
        `fci_dim` is that number.
        """
        self._require_measurable('to_fcivec')
        ne = self.nelec
        if ne is None:
            raise ValueError('Mps.to_fcivec: no electron count; construct with n_elec=')
        dim = self.fci_dim()
        if max_dim is not None and dim > max_dim:
            raise ValueError(f'Mps.to_fcivec: {dim} string pairs is above max_dim={max_dim}; '
                             f'this walks the chain once per pair. Raise max_dim to force it.')
        return ci_to_mps.mps_to_fcivec(self.tensors, self.norb, ne)

    def amplitude(self, occ):
        """The coefficient of one occupation string (0/1/2/3 per orbital = empty/a/b/doubly)."""
        self._require_measurable('amplitude')
        if len(occ) != self.norb:
            raise ValueError(f'Mps.amplitude: {len(occ)} occupations for {self.norb} orbitals')
        return ci_to_mps.mps_amplitude(self.tensors, occ)

    # --------------------------------------------------------------------------------- checks

    def canonical_error(self, side='right'):
        """Max |X - I| per site. Right-canonicality is what the engine's reseed path depends on;
        a nonzero value here does not crash, it returns a wrong energy.

        Structural, so an environment basis is fine to check -- it just has to be complete.
        """
        self._require_complete('canonical_error')
        return ci_to_mps.mps_canonical_error(self.tensors, side=side)

    def sparsity(self):
        """``(block elements, dense elements)`` -- what the file stores against what it would."""
        return mps_io.sparsity(self.tensors, self.bond_qs)

    def _require_complete(self, what):
        if not self.is_complete:
            absent = [k for k, t in enumerate(self.tensors) if t is None]
            raise ValueError(f'Mps.{what}: sites {absent} are absent')

    def _require_measurable(self, what):
        """`origin` decides, not the site count.

        An `ENGINE_ENV` chain is an environment basis: contracting it would return a plausible
        number that is not an amplitude of anything. Blocking on `is_complete` instead would let
        a hand-completed one through, and would block an engine state the day the centre starts
        travelling with it.
        """
        if self.origin == ENGINE_ENV:
            raise ValueError(
                f'Mps.{what}: this came from Dmrg.export_mps(), which exports the environment '
                'isometries — sites 1..K-2, no edges and no retained centre. It seeds; it is not '
                'a wavefunction. Two ways out, neither built yet: export psi0 and the two edge '
                'tensors so the chain is a state, or sample the amplitudes the way block2 does. '
                f'Use Mps.from_ci(...) for a state today, or pass origin={ENGINE!r} if you have '
                'completed the chain yourself.')
        self._require_complete(what)
