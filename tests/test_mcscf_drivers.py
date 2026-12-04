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

"""The stock-PySCF driver surfaces that consume our RDMs, end to end.

These are the paths PySCF walks after the CI solve — `cas_natorb`, `canonicalize`,
`analyze`, `as_scanner`, `density_fit`, `frozen`, `get_grad` — and every one of them is fed by
`make_rdm1s` / `make_rdm12s`. They are exercised end to end by no other gate in the suite, and
none of them fails loudly when the RDM conventions drift: a swapped alpha/beta block gives
plausible natural occupations, a mis-scaled 2-RDM gives an orbital gradient that merely
converges somewhere else. So this file guards against drift rather than hunting bugs, and it
is deliberately the *driver's* view of our output rather than ours.

Selected from the upstream suites a swapped fcisolver has to survive:
`mcscf/test/test_casci.py` (`cas_natorb`, `reset`), `test_mc1step.py` (`get_grad`,
`scanner`, `frozen`, `casci_in_casscf`), `test_umc1step.py` (`frozen`), `test_n2_df.py`
(density fitting), `test_addons.py` (`canonicalize`, natural orbitals).

WHY N2/cc-pVDZ AND NOT SOMETHING SMALLER
----------------------------------------
The CASSCF cases need a system whose orbital optimization actually converges, and that is
not automatic here: **MPS restart is off by default, so every macroiteration is a fresh DMRG
run** and the CI update is not perfectly smooth across iterations. On N2/STO-3G CAS(4,4) the
optimizer is still 4.7e-03 above pyscf with `|grad| = 1.7e-03` after 12 macroiterations.
On N2/cc-pVDZ CAS(4,4) — the system `test_restricted_dmrgci_N2.py` already uses, at the
published dmrgscf reference — plain, DF and frozen CASSCF all converge to pyscf within
1.4e-09 with `|grad| ~ 3e-06`. So the molecule is chosen for a converging orbital surface,
and the mean field is shared with that file's conventions (`conv_tol = 1e-12`, because a
loosely converged reference sits on a bifurcation).

`max_bond = 4**(ncas//2)` throughout: the MPS is exact, `dw == 0`, so any disagreement is
the driver surface and never truncation.

FIVE UNRESTRICTED GAPS THAT ARE PYSCF'S, NOT OURS
-------------------------------------------------
Asserted against *stock* pyscf so a future upstream fix shows up here as a failure rather
than as a silently dead test:

- `UCASCI.cas_natorb()` raises `RuntimeError('TODO: UCAS natural orbitals')` — literally
  unimplemented at `mcscf/addons.py:785`.
- `UCASCI` defines no `canonicalize`, so it inherits the restricted one, which assumes an
  int `ncore` and dies on the tuple.
- `UCASSCF` has no `get_grad` at all; it lives on `mc1step.CASSCF` only.
- `UCASSCF.density_fit().kernel()` dies in `mcscf/df.py:307` (`nao, nmo = mo.shape`), which
  assumes a restricted `mo_coeff` and cannot unpack the (alpha, beta) pair. See
  `DensityFitting` at the end of this file, which also covers the DF routes that do work.
- `UCASSCF` runs `mc1step.rotate_orb_cc`, which reads `scale_restoration` when a step leaves
  the trust region, and does not define it: `AttributeError` mid-run. `DMRGSCF` adds it.
  See `ScaleRestoration`.

The `canonicalize` one has a wrinkle. Stock pyscf fails it *early*, in
`direct_uhf.make_rdm1`, which refuses to spin-trace at all (`ValueError: Spin trace for
UHF-FCI density matrices.`) because alpha and beta RDMs are expressed in different orbital
bases for a UHF reference. Our `make_rdm1` does return the trace — deliberately, and
`test_unrestricted_dmrgci_O2.py` gates it — so with our solver `canonicalize` gets *further*
before dying on the `ncore` tuple. No wrong number comes out, and nothing in the driver's
unrestricted path calls it (`UCASSCF` uses `make_rdm12s` exclusively, umc1step.py:262). But
if upstream ever fixes the `ncore` bug, that path would start producing a spin-traced
natural-orbital basis for UHF orbitals, which is exactly what pyscf's guard exists to
prevent. `test_make_rdm1_traces_where_stock_pyscf_refuses` pins the asymmetry so the day
that changes is not a surprise.
"""

import io
import unittest

import numpy as np
from _common import rdm_energy_residual, rdm_tolerance, requires_engine
from pyscf import gto, mcscf, scf

from exa_dmrg.scf import DMRGCASCI, DMRGSCF

# Restricted: the molecule, basis and active space of test_restricted_dmrgci_N2.py.
NCAS, NELECAS = 4, 4
MAX_BOND = 4 ** (NCAS // 2)  # 16: exact for 4 active orbitals, so dw == 0
BOND = 1.4

# Unrestricted: O2 triplet, the cheap STO-3G version of test_unrestricted_dmrgci_O2.py's
# cell. Only the three upstream gaps are checked there, so it never needs to be accurate.
U_NCAS, U_NELECAS = 4, (4, 2)

_MF = {}


def restricted_mf():
    if "r" not in _MF:
        mol = gto.M(
            atom=[["N", (0, 0, -BOND / 2)], ["N", (0, 0, BOND / 2)]],
            basis="ccpvdz",
            verbose=0,
        )
        mf = scf.RHF(mol)
        mf.verbose = 0
        mf.conv_tol = 1e-12
        mf.kernel()
        _MF["r"] = mf
    return _MF["r"]


def unrestricted_mf():
    if "u" not in _MF:
        mol = gto.M(atom="O 0 0 .604; O 0 0 -.604", basis="sto-3g", spin=2, verbose=0)
        mf = scf.UHF(mol)
        mf.verbose = 0
        mf.conv_tol = 1e-12
        mf.kernel()
        _MF["u"] = mf
    return _MF["u"]


@requires_engine
class RestrictedPostProcessing(unittest.TestCase):
    """`CASCI.kernel` is not the end of the call chain — canonicalization runs by default,
    and users reach for natural orbitals and `analyze()` straight afterwards. One shared
    solve: these look at different views of the same state, and the engine caches its
    measurements until the next compute(), so re-solving per assertion buys nothing."""

    @classmethod
    def setUpClass(cls):
        mf = restricted_mf()
        cls.mc = DMRGCASCI(mf, NCAS, NELECAS, max_bond=MAX_BOND, e_conv=1e-10)
        cls.mc.verbose = 0
        cls.mc.kernel()
        cls.ref = mcscf.CASCI(mf, NCAS, NELECAS)
        cls.ref.verbose = 0
        cls.ref.kernel()

    @classmethod
    def tearDownClass(cls):
        cls.mc.fcisolver.cleanup()

    def test_the_premise_the_energy_is_exact(self):
        """Everything below compares a post-processing product against pyscf's. That is only
        meaningful if the underlying state is the same state, so pin it first."""
        self.assertAlmostEqual(self.mc.e_tot, self.ref.e_tot, 10)
        self.assertLess(self.mc.fcisolver.discarded_weight(), 1e-12)

    def test_cas_natorb_occupations_match_pyscf(self):
        """Natural occupations come straight out of `make_rdm1`, so a mis-scaled,
        transposed or mis-ordered block lands here as plausible-but-wrong numbers rather
        than as an error. Sorted, because a degenerate pair may come back in either order.

        What this canNOT see is an alpha/beta swap: the state is a closed-shell singlet, so
        the two blocks agree to 1.4e-07 — below the tolerance this test can reasonably
        carry. That case is covered where it is actually visible, by
        `test_unrestricted_dmrgci_O2.test_make_rdm12s_matches_fci_block_by_block`, and it
        cannot be covered *here* at all because `cas_natorb` is unimplemented upstream for
        UCASCI (see the class below)."""
        occ = np.sort(np.asarray(self.mc.cas_natorb()[2], dtype=float))
        ref = np.sort(np.asarray(self.ref.cas_natorb()[2], dtype=float))
        np.testing.assert_allclose(occ, ref, atol=5e-6, rtol=0)

    def test_cas_natorb_occupations_carry_all_the_electrons(self):
        """The returned vector spans the whole MO set, not just the active window, so it
        must account for the core as well — an active-only slice would sum to nelecas."""
        occ = np.asarray(self.mc.cas_natorb()[2], dtype=float)
        self.assertEqual(occ.shape, (self.mc.mo_coeff.shape[1],))
        self.assertAlmostEqual(occ.sum(), self.mc.mol.nelectron, 8)
        self.assertGreaterEqual(occ.min(), -1e-10)
        self.assertLessEqual(occ.max(), 2.0 + 1e-10)

    def test_canonicalize_returns_a_full_mo_set(self):
        """CASCI.kernel calls this by default (`canonicalization = True`), so it is
        load-bearing on every CASCI run."""
        mo, _ci, occ = self.mc.canonicalize()
        self.assertEqual(np.shape(mo), np.shape(self.mc.mo_coeff))
        self.assertEqual(np.shape(occ), (self.mc.mo_coeff.shape[1],))

    def test_analyze_produces_a_report(self):
        """The first thing a user calls. It probes the fcisolver for optional members
        (`large_ci` among them), so it is also a check that our FORBIDDEN list has not
        acquired something PySCF wants here."""
        mc = self.mc
        stdout, verbose = mc.stdout, mc.verbose
        try:
            mc.stdout, mc.verbose = io.StringIO(), 4
            mc.analyze()
            written = mc.stdout.getvalue()
        finally:
            mc.stdout, mc.verbose = stdout, verbose
        self.assertIn("natural occ", written.lower())

    def test_natorb_flag_does_not_move_the_energy(self):
        """`natorb = True` re-solves in the natural-orbital basis. The active space is
        unitarily equivalent, so the energy must not move — if it does, the rotation and
        the RDM that produced it disagree."""
        mc = DMRGCASCI(restricted_mf(), NCAS, NELECAS, max_bond=MAX_BOND, e_conv=1e-10)
        mc.verbose = 0
        mc.natorb = True
        try:
            mc.kernel()
            self.assertAlmostEqual(mc.e_tot, self.ref.e_tot, 9)
        finally:
            mc.fcisolver.cleanup()


@requires_engine
class UnrestrictedPostProcessing(unittest.TestCase):
    """The same surfaces on the unrestricted path, where three of them are unimplemented
    upstream. Each is asserted against stock pyscf too, so these read as "pyscf does not do
    this" rather than "we do not do this" — and an upstream fix fails the test instead of
    leaving a dead one behind."""

    @classmethod
    def setUpClass(cls):
        mf = unrestricted_mf()
        cls.mc = DMRGCASCI(mf, U_NCAS, U_NELECAS, max_bond=MAX_BOND, e_conv=1e-10)
        cls.mc.verbose = 0
        cls.mc.kernel()
        cls.ref = mcscf.UCASCI(mf, U_NCAS, U_NELECAS)
        cls.ref.verbose = 0
        cls.ref.kernel()

    @classmethod
    def tearDownClass(cls):
        cls.mc.fcisolver.cleanup()

    def test_the_premise_this_is_the_unrestricted_path(self):
        self.assertIsInstance(self.mc, mcscf.ucasci.UCASCI)
        self.assertIsInstance(self.mc.ncore, tuple)
        self.assertAlmostEqual(self.mc.e_tot, self.ref.e_tot, 10)

    def test_cas_natorb_is_unimplemented_upstream(self):
        """mcscf/addons.py:785 — `raise RuntimeError('TODO: UCAS natural orbitals')`.
        Nothing reaches our solver at all."""
        with self.assertRaises(RuntimeError):
            self.ref.cas_natorb()
        with self.assertRaises(RuntimeError):
            self.mc.cas_natorb()

    def test_canonicalize_is_unsupported_upstream(self):
        """UCASCI inherits the restricted `canonicalize`, which assumes an int `ncore`.
        Both fail; they fail in different places, which is the next test."""
        # the errors are PySCF's, of whatever type its failure raises
        with self.assertRaises(Exception):  # noqa: B017
            self.ref.canonicalize()
        with self.assertRaises(Exception):  # noqa: B017
            self.mc.canonicalize()

    def test_make_rdm1_traces_where_stock_pyscf_refuses(self):
        """The asymmetry behind the previous test, pinned deliberately.

        `direct_uhf.make_rdm1` raises rather than spin-trace, because for a UHF reference
        the alpha and beta RDMs are in different orbital bases. We do return the trace (a
        documented choice, gated in test_unrestricted_dmrgci_O2.py), so our solver survives
        further into `canonicalize` before the `ncore` tuple stops it. Harmless while that
        bug stands and while the driver uses make_rdm12s exclusively — but this is the
        tripwire if either changes."""
        with self.assertRaises(ValueError):
            self.ref.fcisolver.make_rdm1(self.ref.ci, U_NCAS, U_NELECAS)
        dm1 = self.mc.fcisolver.make_rdm1(self.mc.ci, U_NCAS, U_NELECAS)
        dm1a, dm1b = self.mc.fcisolver.make_rdm1s(self.mc.ci, U_NCAS, U_NELECAS)
        np.testing.assert_allclose(dm1, dm1a + dm1b, atol=1e-12, rtol=0)
        self.assertAlmostEqual(np.trace(dm1), sum(U_NELECAS), 10)

    def test_analyze_produces_a_report(self):
        mc = self.mc
        stdout, verbose = mc.stdout, mc.verbose
        try:
            mc.stdout, mc.verbose = io.StringIO(), 4
            mc.analyze()
            written = mc.stdout.getvalue()
        finally:
            mc.stdout, mc.verbose = stdout, verbose
        self.assertTrue(written.strip())


@requires_engine
class Scanner(unittest.TestCase):
    """`as_scanner()` drives PES scans and geometry optimization, and is the only surface
    that calls the *same* solver object on a *different* molecule. The session holds at most
    one MPS, so the risk is not a crash but a stale one."""

    def test_scanner_reproduces_pyscf_at_both_geometries(self):
        mc = DMRGCASCI(restricted_mf(), NCAS, NELECAS, max_bond=MAX_BOND, e_conv=1e-10)
        mc.verbose = 0
        sol = mc.fcisolver
        try:
            scan = mc.as_scanner()
            geometries = ("N 0 0 0; N 0 0 1.1", "N 0 0 0; N 0 0 1.25")
            energies = [scan(g) for g in geometries]

            self.assertIs(scan.fcisolver, sol, "the scanner must reuse the same solver")
            self.assertEqual(sol._ncall, len(geometries))
            for geom, e in zip(geometries, energies):
                mf = scf.RHF(gto.M(atom=geom, basis="ccpvdz", verbose=0))
                mf.verbose = 0
                mf.conv_tol = 1e-12
                mf.kernel()
                ref = mcscf.CASCI(mf, NCAS, NELECAS)
                ref.verbose = 0
                ref.kernel()
                self.assertAlmostEqual(e, ref.e_tot, 8)
            self.assertNotAlmostEqual(energies[0], energies[1], 3)
        finally:
            sol.cleanup()

    def test_the_retained_state_is_the_last_geometry_not_the_first(self):
        """The leak check, and the reason it uses the energy-reconstruction invariant
        rather than an identity comparison: `id(session)` is worthless here, because a
        freed session and its replacement routinely land at the same address. Rebuilding
        the energy from the RDMs against the *current* geometry's integrals is decisive —
        a stale state from the previous geometry is off by the whole binding-curve
        difference, not by a tolerance. The correct state reconstructs to roundoff against a
        1e-09 tolerance, while geometry 1's state would leave a 4.3e-02 residual.
        The two geometries are 0.15 A apart for exactly that reason."""
        mc = DMRGCASCI(restricted_mf(), NCAS, NELECAS, max_bond=MAX_BOND, e_conv=1e-10)
        mc.verbose = 0
        sol = mc.fcisolver
        try:
            scan = mc.as_scanner()
            scan("N 0 0 0; N 0 0 1.1")
            e_last = scan("N 0 0 0; N 0 0 1.25")
            self.assertAlmostEqual(sol._last["energy"], e_last, 12)
            self.assertLessEqual(rdm_energy_residual(scan), rdm_tolerance(scan))
        finally:
            sol.cleanup()


@requires_engine
class CasscfPlumbing(unittest.TestCase):
    """The orbital optimizer's own options. These matter more than they look: the gradient
    that drives every one of them is built entirely from our `make_rdm12s`, so a converged
    CASSCF with a small gradient is the sharpest available statement that the 2-RDM is
    right in the *driver's* convention rather than only in ours."""

    @classmethod
    def setUpClass(cls):
        mc = DMRGSCF(restricted_mf(), NCAS, NELECAS, max_bond=MAX_BOND, e_conv=1e-10)
        mc.verbose = 0
        mc.kernel()
        cls.plain = mc
        ref = mcscf.CASSCF(restricted_mf(), NCAS, NELECAS)
        ref.verbose = 0
        ref.kernel()
        cls.ref = ref

    @classmethod
    def tearDownClass(cls):
        cls.plain.fcisolver.cleanup()

    def test_plain_casscf_converges_to_pyscf(self):
        self.assertTrue(self.plain.converged)
        self.assertAlmostEqual(self.plain.e_tot, self.ref.e_tot, 8)

    def test_get_grad_is_small_at_convergence(self):
        """`mc.get_grad()` is the orbital gradient assembled from our 2-RDM. At a converged
        stationary point it must vanish; a mis-scaled or mis-ordered RDM block still lets
        the optimizer stop somewhere, but not with a small gradient here."""
        norm = np.linalg.norm(self.plain.get_grad())
        self.assertLess(norm, 1e-4)

    def test_get_grad_is_absent_upstream_on_the_unrestricted_path(self):
        """Not our omission: it is defined on mc1step.CASSCF only. Pinned so that if
        upstream adds it, we find out and gate it too."""
        self.assertFalse(
            hasattr(mcscf.UCASSCF(unrestricted_mf(), U_NCAS, U_NELECAS), "get_grad")
        )

    def test_density_fit_casscf(self):
        """DF rebuilds the active-space ERI, so this checks `_normalize_integrals` still
        sees the 4-fold packed layout it expects. Compared against pyscf's *DF* CASSCF —
        DF is an approximation, so the conventional result is the wrong reference."""
        mc = DMRGSCF(
            restricted_mf(), NCAS, NELECAS, max_bond=MAX_BOND, e_conv=1e-10
        ).density_fit()
        mc.verbose = 0
        ref = mcscf.CASSCF(restricted_mf(), NCAS, NELECAS).density_fit()
        ref.verbose = 0
        try:
            mc.kernel()
            ref.kernel()
            self.assertTrue(mc.converged)
            self.assertAlmostEqual(mc.e_tot, ref.e_tot, 8)
            self.assertNotAlmostEqual(
                mc.e_tot,
                self.ref.e_tot,
                6,
                msg="DF must actually change the energy, else this gate would pass without exercising DF at all",
            )
        finally:
            mc.fcisolver.cleanup()

    def test_frozen_casscf(self):
        """`frozen` removes orbital-rotation degrees of freedom, so the result is
        variationally *above* the unconstrained one — asserted, because matching pyscf
        alone would also pass if `frozen` were silently ignored by both."""
        mc = DMRGSCF(restricted_mf(), NCAS, NELECAS, max_bond=MAX_BOND, e_conv=1e-10)
        mc.verbose = 0
        mc.frozen = 2
        ref = mcscf.CASSCF(restricted_mf(), NCAS, NELECAS)
        ref.verbose = 0
        ref.frozen = 2
        try:
            mc.kernel()
            ref.kernel()
            self.assertTrue(mc.converged)
            self.assertAlmostEqual(mc.e_tot, ref.e_tot, 8)
            self.assertGreater(mc.e_tot, self.plain.e_tot)
        finally:
            mc.fcisolver.cleanup()

    def test_frozen_ucasscf(self):
        """The unrestricted counterpart — upstream `test_umc1step.test_frozen`. Cheap
        system: what is under test is that `frozen` reaches the optimizer at all on the
        UCASSCF path, not the O2 orbital surface."""
        mf = unrestricted_mf()
        mc = DMRGSCF(mf, U_NCAS, U_NELECAS, max_bond=MAX_BOND, e_conv=1e-10)
        mc.verbose = 0
        mc.frozen = 2
        ref = mcscf.UCASSCF(mf, U_NCAS, U_NELECAS)
        ref.verbose = 0
        ref.frozen = 2
        try:
            mc.kernel()
            ref.kernel()
            self.assertIsInstance(mc, mcscf.umc1step.UCASSCF)
            self.assertAlmostEqual(mc.e_tot, ref.e_tot, 7)
        finally:
            mc.fcisolver.cleanup()


@requires_engine
class DensityFitting(unittest.TestCase):
    """DF reaches the solver by two routes, and this class gates the one the shortcuts take.

    `CasscfPlumbing.test_density_fit_casscf` covers `mc.density_fit()` — DF applied to the
    *CASSCF object*, on a conventional mean field. The commoner spelling is a density-fitted
    *mean field* (`scf.RHF(mol).density_fit()`), which the `DMRGSCF`/`DMRGCASCI` shortcuts
    route to `DFCASSCF`/`DFCASCI` on their `getattr(mf, 'with_df', None)` branch, gated here.

    Why it holds: DF does not change what `get_h2eff()` hands us. It rebuilds the active-space
    ERI from the 3-centre integrals but returns it in the *same* 4-fold packed `(npair, npair)`
    layout as the conventional path, so `_normalize_integrals`' `ao2mo.restore(1, ...)` is
    already correct. That is asserted below rather than assumed — if upstream ever hands the
    solver `cderi` itself, or an unpacked array, this is where it surfaces.
    """

    @classmethod
    def setUpClass(cls):
        if "r_df" not in _MF:
            mf = scf.RHF(restricted_mf().mol).density_fit()
            mf.verbose = 0
            mf.conv_tol = 1e-12
            mf.kernel()
            _MF["r_df"] = mf
        cls.dfmf = _MF["r_df"]

    def test_the_premise_df_actually_changes_the_answer(self):
        """Guards every assertion below: if DF were a no-op the agreement checks would pass
        without exercising DF at all. 4-fold packed either way — that sameness is the reason
        the interface holds, so it is pinned, not relied on silently."""
        ours = mcscf.CASCI(self.dfmf, NCAS, NELECAS)
        conv = mcscf.CASCI(restricted_mf(), NCAS, NELECAS)
        ours.verbose = conv.verbose = 0
        npair = NCAS * (NCAS + 1) // 2
        self.assertEqual(np.asarray(ours.get_h2eff()).shape, (npair, npair))
        self.assertEqual(np.asarray(conv.get_h2eff()).shape, (npair, npair))
        self.assertNotAlmostEqual(ours.kernel()[0], conv.kernel()[0], 6)

    def test_dmrgcasci_routes_a_df_mean_field_to_dfcasci(self):
        """The `with_df` branch of the DMRGCASCI shortcut, end to end. DF is an
        approximation, so DF-CASCI is the only correct reference — the conventional one
        would be wrong by ~1e-04 here."""
        mc = DMRGCASCI(self.dfmf, NCAS, NELECAS, max_bond=MAX_BOND, e_conv=1e-10)
        mc.verbose = 0
        ref = mcscf.CASCI(self.dfmf, NCAS, NELECAS)
        ref.verbose = 0
        try:
            mc.kernel()
            ref.kernel()
            self.assertIsInstance(mc, mcscf.df._DFCASCI)
            self.assertAlmostEqual(mc.e_tot, ref.e_tot, 10)
        finally:
            mc.fcisolver.cleanup()

    def test_dmrgscf_routes_a_df_mean_field_to_dfcasscf(self):
        """Same branch on the CASSCF shortcut. Only the routing plus a converged energy is
        under test; `test_density_fit_casscf` already gates the DF orbital surface itself."""
        mc = DMRGSCF(self.dfmf, NCAS, NELECAS, max_bond=MAX_BOND, e_conv=1e-10)
        mc.verbose = 0
        ref = mcscf.CASSCF(self.dfmf, NCAS, NELECAS)
        ref.verbose = 0
        try:
            mc.mc2step()
            ref.kernel()
            self.assertIsInstance(mc, mcscf.mc1step.CASSCF)
            self.assertTrue(getattr(mc, "with_df", None))
            self.assertTrue(mc.converged)
            self.assertAlmostEqual(mc.e_tot, ref.e_tot, 8)
        finally:
            mc.fcisolver.cleanup()

    def test_a_density_fitted_uhf_goes_to_the_unrestricted_path(self):
        """The dispatch order in both shortcuts is load-bearing, and worth 16 mHa.

        `mcscf.DFCASSCF` accepts a UHF reference *without complaint*: `mcscf/__init__.py`
        :188-189 is a bare `mf.to_rhf()` with no `logger.warn` beside it, so a UHF goes to
        `DFROHF` and solves a spin-restricted problem — for O2 triplet CAS(4,2+2) a
        different, more constrained wavefunction, not a rounding difference. Note the
        asymmetry with the test above: the *unrestricted* entry points announce their
        DF-to-conventional switch, the restricted one does not announce its
        unrestricted-to-restricted switch. Only the unannounced direction is a hazard.

        So the `isinstance(mf, scf.uhf.UHF)` test has to come before the `with_df` test in
        `DMRGSCF`/`DMRGCASCI`. Reordering those two branches is a silent wrong answer, which
        is exactly the kind of change a test has to catch; the docstrings state the order and
        this test holds it.

        No DMRG runs on the upstream half — the hazard is entirely pyscf's, and pinning it
        with stock pyscf keeps this honest about whose behaviour it is."""
        mf = scf.UHF(unrestricted_mf().mol).density_fit()
        mf.verbose = 0
        mf.conv_tol = 1e-12
        mf.kernel()
        self.assertTrue(getattr(mf, "with_df", None), "premise: the mean field is DF")

        mf.stdout = io.StringIO()
        mf.verbose = 4
        restricted = mcscf.DFCASSCF(mf, U_NCAS, U_NELECAS)
        self.assertEqual(
            mf.stdout.getvalue(), "", "the spin-restriction is unannounced"
        )
        mf.verbose = 0

        unrestricted = mcscf.UCASSCF(mf, U_NCAS, U_NELECAS)
        restricted.verbose = unrestricted.verbose = 0
        self.assertNotIsInstance(restricted, mcscf.umc1step.UCASSCF)
        self.assertGreater(abs(restricted.kernel()[0] - unrestricted.kernel()[0]), 1e-3)

        for shortcut, expected in (
            (DMRGSCF, mcscf.umc1step.UCASSCF),
            (DMRGCASCI, mcscf.ucasci.UCASCI),
        ):
            mc = shortcut(mf, U_NCAS, U_NELECAS, max_bond=MAX_BOND, e_conv=1e-10)
            try:
                self.assertIsInstance(mc, expected)
            finally:
                mc.fcisolver.cleanup()

    def test_ucasscf_undoes_df_deliberately_and_says_so(self):
        """DF-UCASSCF/UCASCI do not exist upstream, and pyscf is explicit about it: both
        entry points call `mf.undo_df()` and emit `logger.warn` first (`mcscf/__init__.py`
        :237-242 and :261-265). So `scf.UHF(mol).density_fit()` + our shortcuts gives DF
        *orbitals* with conventional 4-centre active-space ERIs — which is upstream's
        documented behaviour, not a silent loss, and the warning reaches our users unchanged
        because the shortcuts call these very functions.

        Pinned at `verbose=4` because the warning is the whole point: at `verbose=0` it
        vanishes and the DF-to-conventional switch really does become invisible."""
        mf = scf.UHF(unrestricted_mf().mol).density_fit()
        mf.verbose = 0
        mf.kernel()
        self.assertTrue(getattr(mf, "with_df", None), "premise: the mean field is DF")

        mf.stdout = io.StringIO()
        mf.verbose = 4
        mc = mcscf.UCASSCF(mf, U_NCAS, U_NELECAS)
        said = mf.stdout.getvalue()
        mf.verbose = 0

        self.assertIn("not available", said)
        self.assertIn("UCASSCF", said)
        self.assertFalse(getattr(mc, "with_df", None))
        self.assertFalse(getattr(mc._scf, "with_df", None))

    def test_density_fit_on_an_unrestricted_mc_is_unimplemented_upstream(self):
        """The fourth unrestricted gap, alongside `cas_natorb`, `canonicalize` and
        `get_grad`. `mcscf/df.py:307` does `nao, nmo = mo.shape`, which assumes a restricted
        `mo_coeff`; the unrestricted path passes the (alpha, beta) pair and it dies unpacking
        it. Asserted against stock pyscf, so an upstream fix fails here rather than leaving a
        dead test — at which point our unrestricted path should be gated against it too."""
        mc = mcscf.UCASSCF(unrestricted_mf(), U_NCAS, U_NELECAS).density_fit()
        mc.verbose = 0
        with self.assertRaises(ValueError):
            mc.kernel()


class ScaleRestoration(unittest.TestCase):
    """The fifth gap. PySCF's FCI solver throughout, so no device."""

    def test_missing_upstream(self):
        from pyscf.mcscf import mc1step, umc1step

        self.assertIs(umc1step.UCASSCF.rotate_orb_cc, mc1step.rotate_orb_cc)
        mc = mcscf.UCASSCF(unrestricted_mf(), U_NCAS, U_NELECAS)
        self.assertFalse(hasattr(mc, "scale_restoration"))

    def test_a_step_out_of_the_trust_region(self):
        """OH 6-31G from the UHF orbitals at max_stepsize = 0.2: the first step leaves the
        trust region, which stock UCASSCF cannot handle and DMRGSCF can."""
        mol = gto.M(atom="O 0 0 0; H 0 0 0.97", basis="6-31g", spin=1, verbose=0)
        mf = scf.UHF(mol)
        mf.verbose, mf.conv_tol = 0, 1e-12
        mf.kernel()
        stock = mcscf.UCASSCF(mf, 3, (2, 1))
        mc = DMRGSCF(mf, 3, (2, 1))
        mc.fcisolver = stock.fcisolver
        for m in (stock, mc):
            m.verbose, m.max_stepsize = 0, 0.2
        with self.assertRaises(AttributeError):
            stock.kernel()
        mc.kernel()
        self.assertTrue(mc.converged)

    def test_restricted_and_casci_are_left_alone(self):
        mc = DMRGSCF(restricted_mf(), NCAS, NELECAS, max_bond=MAX_BOND)
        self.assertNotIn("scale_restoration", vars(mc))
        mc = DMRGCASCI(unrestricted_mf(), U_NCAS, U_NELECAS, max_bond=MAX_BOND)
        self.assertFalse(hasattr(mc, "scale_restoration"))


class ShortcutAttributes(unittest.TestCase):
    """The attributes the shortcuts add are registered, so PySCF's check_sanity stays quiet."""

    def check(self, mc):
        mc.stdout = io.StringIO()
        mc.verbose = 4
        mc.check_sanity()
        self.assertNotIn("does not have attributes", mc.stdout.getvalue())

    def test_casci_and_casscf(self):
        self.check(DMRGCASCI(restricted_mf(), NCAS, NELECAS, max_bond=MAX_BOND))
        self.check(DMRGSCF(restricted_mf(), NCAS, NELECAS, max_bond=MAX_BOND))

    def test_unrestricted(self):
        self.check(DMRGCASCI(unrestricted_mf(), U_NCAS, U_NELECAS, max_bond=MAX_BOND))


if __name__ == "__main__":
    unittest.main()
