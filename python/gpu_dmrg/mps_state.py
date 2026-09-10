"""`Mps` -- a matrix product state with (N, 2Sz) bond labels, and the conversions on it.

One object instead of a `(tensors, bond_qs)` pair and a handful of free functions. Nothing here
reimplements anything: `mps_io` owns the file, `ci_to_mps` owns the CI conversion, and this is the
interface over them, so there is one code path under the gates.

    from mps_state import Mps

    Mps.from_ci(dets, norb)              a determinant list (`ci_to_mps.cisd_dets`, an SCI code)
    Mps.from_engine(drv.export_state())  the engine's retained STATE, centre included
    Mps.from_env_chain(chain, norb)      `Dmrg.export_mps()`'s triples: a BASIS, not a state
    Mps.load(path)                       a file

    mps.to_chain()                       the triples `Dmrg.trial_mps` takes
    mps.save(path)                       the block-sparse file
    mps.to_fcivec()                      a PySCF FCI-shaped array, size permitting
    mps.amplitude(occ)                   one coefficient

TWO ENGINE ROUTES, and the names say which is which. `from_env_chain` is deliberately not called
`from_chain`: what `export_mps()` hands over is an isometry chain -- a change of basis -- and an
object built from it is not a wavefunction however complete it looks. `from_engine` is the one
that gives a state. The two are not steps of each other; see `from_env_chain` for why a centre
cannot simply be attached to an exported chain.

WHAT IT IS, AND WHETHER IT CAN BE MEASURED. `Dmrg.export_mps()` gives the environment
isometries -- sites 1..K-2, no edges, and not the retained centre. That is a trial start, and it
saves, but it is not a wavefunction, so `to_fcivec`/`amplitude` refuse it. The refusal is on
`origin` (`ENGINE_ENV`) rather than on the site count, because being a basis is a fact about
where the tensors came from: a hand-completed chain would pass a site count and still not be a
state.
`Dmrg.export_state()` is the route that does carry the centre, and `Mps.from_engine` turns it
into a measurable `ENGINE` state. `is_measurable` answers the question directly.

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
"""`Dmrg.export_mps()`: the environment isometries, no centre and no edges. Starts a run, does not
measure -- and that is a property of where it came from, not of how many sites happen to be
there, so it is recorded rather than inferred."""

ENGINE = 'engine'
"""An engine state whose centre travels with it: `Mps.from_engine`, off `Dmrg.export_state()`.
The whole wavefunction, so it can be measured."""

# WHERE THE CENTRE COMES FROM, since this is the difference between the two engine origins.
# `QopsSession::export_mps` returns `st_.CenvBc[k]` for k = 1..K-2 and nothing else, which is a
# basis; `QopsSession::export_state` (src/qops/session.cpp) adds `st_.psi0` — the retained
# two-site centre — plus the basis its two indices live in, and says which isometry chain the
# last sweep half left FRESH. That last part is the whole subtlety: a half-sweep updates one
# chain and leaves the other belonging to the previous half, so `from_engine` takes the fresh
# side and, when that side is the system one, re-gauges the chain to right-canonical. The
# alternative — transporting psi0 along the chain — would go through the driver's White
# prediction, which is a starting guess projected onto the retained bases, not a re-gauge.
#
# The `center` slot `mps_io` reserves stays unused and reserved: a state that has been
# canonicalized carries its weight in site 0, so the file is an ordinary complete chain and the
# format needs no version bump.
#
# STILL NOT HERE: sampling. `to_fcivec` enumerates every (alpha, beta) string pair, so it stops
# being possible long before DMRG does; block2 samples determinants with probability |c|^2
# instead. That needs amplitudes, and amplitudes needed the complete chain — so it was always
# after this, and it replaces the enumeration rather than the missing tensors.

_FCI_DIM_CAP = 100_000
"""`to_fcivec` walks the chain once per (alpha, beta) string pair. Measured: 4,900 pairs 0.13 s,
63,504 pairs 13 s -- so the cap is about half a minute. `max_dim` overrides it."""


class Mps:
    """A right-canonical MPS: site tensors ``T[l, n, r]`` plus one (N, 2Sz) table per bond.

    ``tensors`` has one entry per orbital, ``None`` where a site is absent, so ``tensors[k]`` is
    always the site index. ``bond_qs`` has ``norb + 1`` entries on the same convention.

    THEY ARE ALL MPS. A wavefunction and an environment basis have the same tensors, the same
    bond tables, the same canonical form and the same file on disk -- one class covers both, and
    everything structural (`to_chain`, `save`, `sparsity`, `canonical_error`, `bond_dims`) works
    on either. What differs is whether the collection is a state or a frame of isometries, and
    that is not visible in the tensors: `origin` records it and `is_measurable` reads it, which
    is why only the two measurements that need a wavefunction -- `to_fcivec` and `amplitude` --
    are gated at all.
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
    def from_env_chain(cls, chain, norb, **meta):
        """From `Dmrg.export_mps()`'s ``(C, block_qn, kept_qn)`` triples: an environment BASIS.

        Named for what it holds rather than for the call it came from, because the object it
        returns is not a wavefunction: sites 1..K-2, right-canonical isometries, no centre and no
        edges. ``origin`` is ``ENGINE_ENV``, so `to_fcivec`/`amplitude` refuse it. For the state,
        use `from_engine` off ``Dmrg.export_state()``.

        WHY THIS IS NOT ONE PIECE SHORT OF A STATE, since it looks like it should be. The obvious
        idea is to take this chain and attach the centre to it. It does not compose: the state's
        centre at bond 0 spans orbitals 0 AND 1, so the state's site 1 IS the centre, while this
        chain's site 1 is an isometry onto the truncated basis of orbitals 1..K-1. Same site,
        different objects, and gluing them would double-count it. `export_state()` therefore
        exports its own chain -- sites bond+2..K-2, the ones the centre does not cover -- rather
        than reusing this one, and `from_engine` assembles from that.

        Pass ``n_elec=``/``two_sz=`` if you want the file to record them (a partial chain cannot
        read them off bond 0). ``origin=ENGINE`` is accepted for a chain you have completed
        yourself, which is a promise this cannot check.
        """
        tensors, bond_qs = mps_io.chain_to_tensors(chain, norb)
        meta.setdefault('origin', ENGINE_ENV)
        return cls(tensors, bond_qs, **meta)

    @classmethod
    def from_engine(cls, state, tol=1e-12, **meta):
        """From `Dmrg.export_state()`: the engine's own converged state, as a wavefunction.

        This is the route `from_env_chain` cannot be. An exported chain is a BASIS -- no centre, no
        edges -- so it is a trial start and nothing more; `export_state()` adds the two-site
        centre, which is what the state was missing, and `origin` comes out `ENGINE`. Everything
        on this object then works, `to_fcivec` included.

        Two shapes arrive here, decided by the parity of the sweep count, and the difference is
        not cosmetic:

          * a BACKWARD-ending half leaves the centre at bond 0 and the env chain fresh, which is
            already the right-canonical form -- only sites 0 and 1 have to be split out of the
            centre.
          * a FORWARD-ending half leaves the centre at bond K-2 and the SYS chain fresh, which is
            LEFT-canonical. The same state, the wrong gauge, so it is re-canonicalized by
            `ci_to_mps.right_canonicalize`.

        Either way what comes back is in the one canonical form the engine and this module agree
        on. ``meta['regauged']`` records whether the sweep was needed, and
        ``meta['gauge_dropped']`` the weight it threw away -- ~1e-30, and a real number rather
        than a formality: it is what says the left-canonical chain had the ranks its bond tables
        claimed.

        THE BOND WIDTHS DEPEND ON THE PARITY; the state does not. A decimation keeps
        ``min(4M, max_bond)`` states whether or not the last of them carry any weight, so the
        engine's chains can be wider than the state's Schmidt ranks, with orthonormal directions
        that have no amplitude in them.

          * backward-ending: already right-canonical, and re-gauging one of those can trim
            nothing -- read as a matrix such a tensor has every singular value exactly 1, and the
            weight that never reaches those directions is in the tensors to their LEFT. So the
            engine's env widths come through as they are.
          * forward-ending: left-canonical, where the same sweep does trim, because there is no
            reason for those singular values to be 1. It comes back at the Schmidt ranks.

        Neither is wrong and both are right-canonical -- ``ci_to_mps.mps_schmidt_weights`` shows
        the padded case as zeros at the tail of a bond's spectrum, and the two parities agree
        spectrum for spectrum. Keeping the engine's bases where they survive is deliberate: they
        are what the engine holds, and handing them back through ``to_chain()`` is what makes the
        trial round trip faithful.
        """
        norb = int(state['norb'])
        bond = int(state['center_bond'])
        sys_fresh = bool(state['sys_fresh'])
        qtot = (int(state['target'][0]), int(state['target'][1]))
        psi = np.asarray(state['psi'], dtype=np.float64)
        l_qn = [(int(n), int(s)) for n, s in state['l_qn']]
        r_qn = [(int(n), int(s)) for n, s in state['r_qn']]
        ml, mr = len(l_qn), len(r_qn)
        if psi.shape != (4 * ml, 4 * mr):
            raise ValueError(f'from_engine: psi is {psi.shape}, expected {(4 * ml, 4 * mr)} from '
                             f'|l_qn|={ml}, |r_qn|={mr}')

        tensors = [None] * norb
        bond_qs = [None] * (norb + 1)
        edge = np.eye(4)

        def agree(what, have, want):
            """The engine names some bases twice. Where it does, they have to match: a bond table
            that disagrees is a convention error, and those do not crash, they misprice a basis.
            """
            have = [(int(n), int(s)) for n, s in have]
            if have != list(want):
                raise ValueError(f'from_engine: {what} is {have}, but the rest of the state says '
                                 f'{list(want)}')
        # Bond tables here are the charge of the part to the RIGHT of the bond, which is what
        # `ci_to_mps` and the env chain use. The engine's SYS bases are labelled by the charge to
        # the LEFT, so those get subtracted from the total on the way in.
        right = [(qtot[0] - n, qtot[1] - s) for n, s in ci_to_mps.QLOC]
        bond_qs[0] = [qtot]
        bond_qs[norb] = [(0, 0)]

        if sys_fresh:
            # A[0..bond-1] then the centre over sites bond, bond+1 = norb-1.
            tensors[0] = edge.reshape(1, 4, 4)          # vacuum (x) orbital 0, never decimated
            bond_qs[1] = right
            for site, c, block_qn, kept_qn in state['chain']:
                site = int(site)
                db, dk = len(block_qn), len(kept_qn)
                c = np.ascontiguousarray(c, dtype=np.float64)
                if c.shape != (4 * db, dk):
                    raise ValueError(f'from_engine: sys site {site} has C {c.shape}, expected '
                                     f'{(4 * db, dk)}')
                tensors[site] = c.reshape(db, 4, dk)    # sys rows are l*4 + n, so this is T[l,n,r]
                if site == 1:
                    agree('the sys chain\'s first block basis', block_qn, ci_to_mps.QLOC)
                bond_qs[site + 1] = [(qtot[0] - n, qtot[1] - s) for n, s in kept_qn]
            agree('the centre\'s left basis', l_qn,
                  [(qtot[0] - n, qtot[1] - s) for n, s in bond_qs[bond]])
            tensors[bond] = psi.reshape(ml, 4, 4)       # mr == 1: col = c2
            tensors[bond + 1] = edge.reshape(4, 4, 1)   # orbital norb-1 (x) vacuum
            bond_qs[bond + 1] = list(ci_to_mps.QLOC)
            agree('the centre\'s right basis', r_qn, [(0, 0)])
        else:
            # The centre over sites 0, 1 then B[2..norb-2]. Site 0 carries no truncation, so the
            # centre's whole left index IS orbital 0's site basis.
            tensors[0] = edge.reshape(1, 4, 4)
            bond_qs[1] = right
            agree('the centre\'s left basis', l_qn, [(0, 0)])
            tensors[1] = psi.reshape(4, 4, mr)          # ml == 1: row = c1
            bond_qs[2] = r_qn
            for site, c, block_qn, kept_qn in state['chain']:
                site = int(site)
                db, dk = len(block_qn), len(kept_qn)
                c = np.ascontiguousarray(c, dtype=np.float64)
                if c.shape != (4 * db, dk):
                    raise ValueError(f'from_engine: env site {site} has C {c.shape}, expected '
                                     f'{(4 * db, dk)}')
                tensors[site] = np.ascontiguousarray(c.reshape(4, db, dk).transpose(2, 0, 1))
                if site == 2:
                    agree('the env chain\'s first kept basis', kept_qn, r_qn)
                if site == norb - 2:
                    agree('the env chain\'s last block basis', block_qn, ci_to_mps.QLOC)
                bond_qs[site] = [(int(n), int(s)) for n, s in kept_qn]
                bond_qs[site + 1] = [(int(n), int(s)) for n, s in block_qn]
            tensors[norb - 1] = edge.reshape(4, 4, 1)
            bond_qs[norb - 1] = list(ci_to_mps.QLOC)

        mps_io.check_chain(tensors, bond_qs)            # shapes against the tables, before algebra
        # Only the sites left of the centre can be out of gauge, so a backward-ending state needs
        # one site swept and not the whole chain -- which also leaves the engine's own env bases
        # exactly as they were rather than replacing them with equivalent ones.
        tensors, bond_qs, dropped = ci_to_mps.right_canonicalize(
            tensors, bond_qs, from_site=(norb - 1 if sys_fresh else 1), tol=tol)
        meta.setdefault('origin', ENGINE)
        meta.setdefault('n_elec', qtot[0])
        meta.setdefault('two_sz', qtot[1])
        return cls(tensors, bond_qs, regauged=bool(sys_fresh), gauge_dropped=float(dropped),
                   **meta)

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
        """The ``(C, block_qn, kept_qn)`` triples `Dmrg.trial_mps` takes -- sites 1..K-2.

        Checks the last bond against `init_renorm_block`'s 4-state basis on the way out, so a
        chain that could not be a trial start raises here rather than inside the engine.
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
        """Max |X - I| per site. Right-canonicality is what the engine's trial-start path
        depends on; a nonzero value here does not crash, it returns a wrong energy.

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
        a hand-completed one through, and would block an `ENGINE` state -- which is a real case
        now that the centre does travel.
        """
        if self.origin == ENGINE_ENV:
            raise ValueError(
                f'Mps.{what}: this came from Dmrg.export_mps(), which exports the environment '
                'isometries — sites 1..K-2, no edges and no retained centre. It is a trial '
                'start; it is not a wavefunction. Use Mps.from_engine(drv.export_state()) '
                'instead: same retained state, with the centre, so it measures. (Or pass '
                'origin=' + repr(ENGINE) +
                ' if you have completed the chain yourself.)')
        self._require_complete(what)
