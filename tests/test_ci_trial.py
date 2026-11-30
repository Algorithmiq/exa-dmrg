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

"""CI wavefunction -> engine starting guess, end to end (`ci_to_mps` -> `Dmrg.trial_mps`).

The two halves of this path are gated separately and neither one alone is enough:

  * `ci_to_mps` gates the conversion in numpy — the result is right-canonical, the row index is
    the one the engine reads, and (the energy case) `mps_to_fcivec` round trips a CISD
    wavefunction back to pyscf's own contraction. That last one is the only check anywhere that
    sees the Eq. (13) sign convention.
  * `compop_trial` (cpp/tests/test_compop_trial.cpp) gates the ENGINE side bit-exactly against restart(),
    with no pyscf in the loop.

What is left, and what this file is, is the join: hand the engine isometries that pyscf produced
and ask whether the state it starts from is the state they describe. The criterion is the one
that matters -- the energy has to be right ON THE FIRST SWEEP. A trial run converging to the right
answer proves nothing, because a cold run gets there too.

The cell is LiH/STO-3G at 1.6 A, one sweep each, against the FAIREST cold reference
(warmup_bond = 0, i.e. the engine's best cold start rather than a deliberately cheap one). An FCI
guess at M = 16, which is lossless here, starts at E_FCI; a CISD guess at M = 11 lands orders of
magnitude closer to E_FCI after one sweep than the cold run does.
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import requires_engine

from exa_dmrg.state import ci as ci_to_mps


@requires_engine
class CiTrial(unittest.TestCase):
    """LiH/STO-3G — small enough that FCI is available as the exact reference and that the FCI
    guess itself fits losslessly, which is what makes the sharpest test below possible."""

    @classmethod
    def setUpClass(cls):
        from pyscf import ao2mo, ci, fci, gto, lib, scf
        from pyscf.fci import direct_spin1

        mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", verbose=0)
        mf = scf.RHF(mol).run()
        cls.norb = mf.mo_coeff.shape[1]
        cls.nelec = mol.nelec
        # Threaded integral transforms are not bit-reproducible. Everything here is
        # compared against a numpy energy built from the SAME arrays, so a wobble would show up
        # as a spurious disagreement rather than as noise.
        with lib.with_omp_threads(1):
            cls.h1e = np.ascontiguousarray(mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff)
            cls.eri = np.ascontiguousarray(
                ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), cls.norb)
            )
        cls.ecore = float(mol.energy_nuc())
        cls._h2e = direct_spin1.absorb_h1e(cls.h1e, cls.eri, cls.norb, cls.nelec, 0.5)
        cls.e_fci, cls.fcivec = fci.FCI(mf).kernel()
        cls.cisdvec = ci.cisd.to_fcivec(ci.CISD(mf).run().ci, cls.norb, cls.nelec)

    # -------------------------------------------------------------------------- helpers

    def rayleigh(self, vec):
        """<v|H|v>/<v|v> + E_nuc through pyscf's own contraction — independent of the engine."""
        from pyscf.fci import direct_spin1

        hc = direct_spin1.contract_2e(self._h2e, vec, self.norb, self.nelec)
        v = vec.ravel()
        return float(v @ hc.ravel()) / float(v @ v) + self.ecore

    def mps_of(self, civec, Dmax=None):
        """(iso, M, E): the engine-ready isometries, the bond dimension that holds them
        losslessly, and the EXACT energy of the state they describe."""
        dets = ci_to_mps.ci_to_dets(civec, self.norb, self.nelec, tol=1e-12)
        d, dvals = ci_to_mps.ci_encoding(dets, self.norb)
        tensors, bond_qs, _ = ci_to_mps.dets_to_mps(d, dvals, self.norb, Dmax=Dmax)
        iso = ci_to_mps.mps_env_isometries(tensors, bond_qs)
        dims = [t.shape[0] for t in tensors] + [tensors[-1].shape[2]]
        e_mps = self.rayleigh(ci_to_mps.mps_to_fcivec(tensors, self.norb, self.nelec))
        return iso, max(dims), e_mps

    def trial(self, iso, M, n_sweeps=1):
        from exa_dmrg import _core

        s = _core.Dmrg(self.h1e, self.eri, self.ecore, sum(self.nelec), 0, gpu=True)
        try:
            return s.trial_mps(iso, M, n_sweeps)[0]
        finally:
            s.cleanup()

    def cold(self, M, n_sweeps=1):
        from exa_dmrg import _core

        s = _core.Dmrg(self.h1e, self.eri, self.ecore, sum(self.nelec), 0, gpu=True)
        try:
            # warmup_bond = 0 (i.e. max_bond) on purpose: the engine's BEST cold start. A cheap
            # warm-up would flatter the trial, and the point is a conservative comparison.
            return s.compute(M, n_sweeps, 0)[0]
        finally:
            s.cleanup()

    # -------------------------------------------------------------------------- the tests

    def test_an_fci_guess_trials_the_exact_energy(self):
        """The sharpest form of "matching energies": the FCI guess is the exact ground state, so
        a correctly trial engine has nothing left to optimize and must report E_FCI immediately.
        Any corruption of the handoff -- a transposed row index, a mislabelled sector, a dropped
        state -- puts the engine in a different space, and a different space cannot contain the
        exact ground state, so the energy would come out ABOVE.
        """
        iso, M, e_mps = self.mps_of(self.fcivec)
        self.assertAlmostEqual(
            e_mps,
            self.e_fci,
            places=10,
            msg="the FCI guess does not describe the FCI state — a converter "
            "problem, not a trial-start one (see ci_to_mps)",
        )
        e_trial = self.trial(iso, M)
        self.assertLess(
            abs(e_trial - e_mps),
            1e-10,
            f"trial {e_trial!r} but the guess describes {e_mps!r}",
        )

    def test_a_cisd_guess_trials_between_its_own_energy_and_fci(self):
        """Two exact bounds, no tuning. The trial superblock contains the guess's state, so one
        variational sweep can only improve on it (E_trial <= E_guess); and no state beats FCI
        (E_trial >= E_FCI). A corrupted handoff breaks the upper bound, because a basis that does
        not contain the guess's state has no reason to reach its energy.
        """
        iso, M, e_mps = self.mps_of(self.cisdvec)
        e_trial = self.trial(iso, M)
        self.assertGreaterEqual(
            e_trial, self.e_fci - 1e-10, "trial below FCI — not variational"
        )
        self.assertLessEqual(
            e_trial,
            e_mps + 1e-10,
            f"trial {e_trial!r} is worse than the guess it started from "
            f"({e_mps!r}) — the engine is not starting from that state",
        )

    def test_the_cisd_trial_beats_the_best_cold_start(self):
        """The reason the feature exists. One trial sweep must land far closer to FCI than one
        cold sweep at the same bond dimension. Asserted at 10x, far below the gain on this cell,
        so the gate does not hinge on the exact figure.
        """
        iso, M, _ = self.mps_of(self.cisdvec)
        err_trial = self.trial(iso, M) - self.e_fci
        err_cold = self.cold(M) - self.e_fci
        self.assertGreater(err_cold, 0.0)
        self.assertLess(
            err_trial,
            0.1 * err_cold,
            f"trial error {err_trial:.2e} vs cold {err_cold:.2e} — the starting guess is not buying anything",
        )

    def test_truncating_the_guess_degrades_the_trial_gracefully(self):
        """The "up to truncation error" half. At every bond dimension the two exact bounds still
        hold, and a coarser guess trials a worse state. Dmax = 2 is deliberately absent: its last
        bond cannot span all four occupations of the final orbital and the converter refuses it
        outright (gated in ci_to_mps).
        """
        errs = []
        for Dmax in (4, 8, 16):
            with self.subTest(Dmax=Dmax):
                iso, M, e_mps = self.mps_of(self.cisdvec, Dmax=Dmax)
                e_trial = self.trial(iso, M)
                self.assertGreaterEqual(e_trial, self.e_fci - 1e-10)
                self.assertLessEqual(e_trial, e_mps + 1e-10)
                errs.append(e_trial - self.e_fci)
        self.assertGreater(
            errs[0], errs[-1], f"a coarser guess did not give a worse state: {errs}"
        )

    def test_the_trial_is_blind_to_the_eq13_phase(self):
        """A documented INVARIANT, not an oversight — and the reason ci_to_mps has to carry the
        energy check.

        Dropping the Eq. (13) sign changes which state the guess describes (11.8 mHa worth, see
        test_ci_to_mps.test_the_energy_gate_detects_a_sign_error) but NOT the trial energy. The
        phase is (-1)^(sum_{i<j} n_ja n_ib); bipartitioned at a bond it factorizes into a left
        part, a right part, and a cross term that depends only on the particle numbers of the two
        halves. Renormalized states have definite (N, 2Sz), so the whole thing is a diagonal +-1
        gauge on the basis -- it changes the basis VECTORS, never their SPAN, and never the
        singular values that decide the truncation. trial_mps consumes only the span, so the
        engine cannot see it.

        The consequence is the point: no engine-level test can ever catch a phase bug, so the
        numpy energy gate in ci_to_mps is the only thing standing between that bug and a silently
        wrong wavefunction wherever the AMPLITUDES are used.
        """
        dets = ci_to_mps.ci_to_dets(self.cisdvec, self.norb, self.nelec, tol=1e-12)
        occ, signed = ci_to_mps.ci_encoding(dets, self.norb)
        # the same determinants, phase dropped
        unsigned = np.array([c for _, c in dets])

        trial = []
        for dvals in (signed, unsigned):
            tensors, bond_qs, _ = ci_to_mps.dets_to_mps(occ, dvals, self.norb)
            dims = [t.shape[0] for t in tensors] + [tensors[-1].shape[2]]
            trial.append(
                self.trial(ci_to_mps.mps_env_isometries(tensors, bond_qs), max(dims))
            )
        e_good, e_bad = trial

        # The premise: the two really do describe different states. Without this the
        # invariant below would be trivially true and would stop meaning anything.
        e_state_good = self.rayleigh(
            ci_to_mps.mps_to_fcivec(
                ci_to_mps.dets_to_mps(occ, signed, self.norb)[0], self.norb, self.nelec
            )
        )
        e_state_bad = self.rayleigh(
            ci_to_mps.mps_to_fcivec(
                ci_to_mps.dets_to_mps(occ, unsigned, self.norb)[0],
                self.norb,
                self.nelec,
            )
        )
        self.assertGreater(
            abs(e_state_good - e_state_bad),
            1e-4,
            "the phase drop did not change the state — nothing is being tested",
        )
        self.assertLess(
            abs(e_good - e_bad),
            1e-8,
            f"the trial energies differ ({e_good!r} vs {e_bad!r}) — the phase is "
            f"NOT a pure gauge here and this invariant needs rewriting",
        )

    def test_a_guess_with_a_short_final_bond_trials(self):
        """The padded last block, end to end. `mps_env_isometries` puts back the occupations of
        the final orbital a CI vector never reached, as zero rows; this is the check that the
        engine takes the result rather than just that the matrix has the right shape.

        A state built only from determinants leaving the last orbital EMPTY gives the shortest
        possible final bond -- one state where the engine wants four -- so the padding is doing
        the most work it ever has to. The engine has to accept it and start no worse than the
        state it was handed.
        """
        keep = np.zeros_like(self.fcivec)
        last = 1 << (self.norb - 1)
        from pyscf.fci import cistring

        na, nb = self.nelec
        strsa = cistring.make_strings(range(self.norb), na)
        strsb = cistring.make_strings(range(self.norb), nb)
        for ia, sa in enumerate(strsa):
            for ib, sb in enumerate(strsb):
                if not (int(sa) & last) and not (int(sb) & last):
                    keep[ia, ib] = self.fcivec[ia, ib]
        self.assertGreater(abs(keep).max(), 0.5, "nothing survived the projection")

        dets = ci_to_mps.ci_to_dets(keep, self.norb, self.nelec, tol=1e-12)
        d, dvals = ci_to_mps.ci_encoding(dets, self.norb)
        tensors, bond_qs, _ = ci_to_mps.dets_to_mps(d, dvals, self.norb)
        self.assertNotEqual(
            [tuple(q) for q in bond_qs[self.norb - 1]],
            ci_to_mps.QLOC,
            "the last bond is already full — this test is not exercising padding",
        )

        iso = ci_to_mps.mps_env_isometries(tensors, bond_qs)
        self.assertEqual(iso["bonds"][self.norb - 1], ci_to_mps.QLOC)
        M = max([t.shape[0] for t in tensors] + [tensors[-1].shape[2]])
        e_mps = self.rayleigh(ci_to_mps.mps_to_fcivec(tensors, self.norb, self.nelec))

        e = self.trial(iso, M)
        self.assertLess(
            e,
            e_mps + 1e-8,
            f"trialling from the padded guess ({e!r}) started worse than the state it encodes ({e_mps!r})",
        )
        self.assertGreater(e, self.e_fci - 1e-8, "below FCI, which is not possible")

    def test_a_malformed_guess_is_rejected_by_the_engine(self):
        """The validation is reachable from Python, not just from C++ (compop_trial gates what it
        checks). Scaling a kept state breaks the orthonormality, which is the cheapest way to be
        sure the guess is inspected at all rather than trusted."""
        iso, M, _ = self.mps_of(self.cisdvec)
        broken = dict(iso, sites=list(iso["sites"]))
        broken["sites"][1] = np.array(iso["sites"][1])
        broken["sites"][1][0] *= 1.5
        with self.assertRaises(RuntimeError):
            self.trial(broken, M)


if __name__ == "__main__":
    unittest.main()
