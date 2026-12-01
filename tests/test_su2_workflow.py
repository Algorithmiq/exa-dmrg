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

"""The spin-adapted session on the shared run: resume, saves and trial starts (``sym='su2'``).

N2/6-31G CAS(8,8) on RHF orbitals, lossless at 128 multiplets (256 U(1) states), so every start
reaches the exact energy and the U(1) engine's lossless run is the reference:

- a resume continues the alternation of the retained state: it starts opposite to the half the
  state ended on, which the gauge of the exported state shows;
- the environment chain of save_isometries() and the system chain of a checkpoint after a forward
  half each start a new session (trial_isometries) that ends within 1e-10 of the run that
  continues the saved one, in core and out of core;
- the RDMs (1e-8) and the mutual information (1e-10) of the singlet and the triplet are the U(1)
  solve's;
- the exported SU(2) chain starts a new session (trial_mps) that ends within 1e-10 of the run that
  continues the exporting one;
- the determinants of the exported state (the uncoupled 2Sz = 2S member) are pyscf's FCI vector's
  and the U(1) solve's, signs included, for the singlet and the triplet.
"""

import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import requires_engine_cpu

M_SU2, M_U1 = 128, 256  # lossless for CAS(8,8)


def n2_cas88():
    from pyscf import ao2mo, gto, mcscf, scf

    mol = gto.M(atom="N 0 0 0; N 0 0 1.12", basis="6-31g", verbose=0)
    mf = scf.RHF(mol).run()
    mc = mcscf.CASCI(mf, 8, 8)
    h1, ecore = mc.get_h1eff()
    g2 = ao2mo.restore(1, mc.get_h2eff(), 8)
    return np.ascontiguousarray(h1), np.ascontiguousarray(g2), float(ecore)


@requires_engine_cpu
class Su2Workflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h1, cls.g2, cls.ecore = n2_cas88()
        cls.tmp = tempfile.TemporaryDirectory()
        u1 = cls.session("u1", 0, sym="u1")
        cls.e_u1, _ = u1.compute(M_U1, 4)
        u1.cleanup()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def session(cls, tag, two_s, sym="su2", **kw):
        from exa_dmrg import _core

        kw.setdefault("gpu", False)
        return _core.Dmrg(
            cls.h1,
            cls.g2,
            cls.ecore,
            8,
            two_s,
            sym=sym,
            n_threads=4,
            scratch_dir=os.path.join(cls.tmp.name, "scr_" + tag),
            **kw,
        )

    def test_resume_continues_the_direction(self):
        for n_sweeps, ended in ((3, "left"), (2, "right")):
            s = self.session(f"resume{n_sweeps}", 0)
            e, _ = s.compute(M_SU2, n_sweeps, warmup_bond=16)
            self.assertAlmostEqual(e, self.e_u1, delta=1e-10)
            self.assertEqual(s.export_state()["gauge"], ended)
            ep, _ = s.project(M_SU2, 1)
            self.assertEqual(
                s.export_state()["gauge"], "right" if ended == "left" else "left"
            )
            self.assertAlmostEqual(ep, self.e_u1, delta=1e-10)
            s.cleanup()

    def check_saves(self, ooc):
        tag = "ooc" if ooc else "ram"
        ckpt = os.path.join(self.tmp.name, "ckpt_" + tag)
        env = os.path.join(self.tmp.name, "env_" + tag)
        a = self.session("a_" + tag, 0, ooc=ooc)
        a.set_checkpoint(ckpt)
        # forward, backward, forward: the checkpoint is the system chain
        a.compute(M_SU2, 3, warmup_bond=16)
        a.save_isometries(env)  # the environment chain of the backward half
        e_cont, _ = a.project(M_SU2, 2)
        a.cleanup()
        for d, side in ((env, "env"), (ckpt, "sys")):
            with open(os.path.join(d, "manifest")) as f:
                lines = f.read().splitlines()
            self.assertIn("sym su2", lines)
            self.assertIn("side " + side, lines)
            b = self.session(f"b_{side}_{tag}", 0, ooc=ooc)
            e, _ = b.trial_isometries(d, M_SU2, 2)
            # a system chain continues backward, an environment chain forward
            self.assertEqual(
                b.export_state()["gauge"], "left" if side == "sys" else "right"
            )
            b.cleanup()
            self.assertAlmostEqual(e, e_cont, delta=1e-10, msg=f"{side} chain, {tag}")
        self.assertAlmostEqual(e_cont, self.e_u1, delta=1e-10)

    def test_saves_start_new_sessions(self):
        self.check_saves(ooc=False)

    def test_saves_start_new_sessions_out_of_core(self):
        self.check_saves(ooc=True)

    def test_a_save_belongs_to_its_symmetry(self):
        env = os.path.join(self.tmp.name, "env_u1")
        u1 = self.session("save_u1", 0, sym="u1")
        u1.compute(M_U1, 2, warmup_bond=16)
        u1.save_isometries(env)
        u1.cleanup()
        with self.assertRaisesRegex(
            RuntimeError, "a U\\(1\\) chain, this session is SU\\(2\\)"
        ):
            self.session("load_su2", 0).trial_isometries(env, M_SU2, 1)

    def test_measurements_are_the_abelian_ones(self):
        """The RDMs and the two-orbital mutual information of the M = S member, singlet and
        triplet, against the U(1) solve of the same 2Sz; the spatial mutual information grows its
        pair transitions through the uncoupled isometries. Davidson converged tightly, so the
        states agree to roundoff."""
        tight = {"dav_rtol": 1e-12}
        for two_s in (0, 2):
            su2 = self.session(f"mi_su2_{two_s}", two_s, tuning=tight)
            su2.compute(M_SU2, 4, warmup_bond=16)
            u1 = self.session(f"mi_u1_{two_s}", two_s, sym="u1", tuning=tight)
            u1.compute(M_U1, 4, warmup_bond=16)
            for x, y in zip(
                (*su2.make_rdm1(), *su2.make_rdm2()), (*u1.make_rdm1(), *u1.make_rdm2())
            ):
                self.assertLess(
                    float(np.abs(np.asarray(x) - np.asarray(y)).max()),
                    1e-8,
                    f"2S = {two_s}, RDMs",
                )
            for spin_orbital in (False, True):
                a = np.asarray(su2.mutual_information(spin_orbital))
                b = np.asarray(u1.mutual_information(spin_orbital))
                self.assertLess(
                    float(np.abs(a - b).max()),
                    1e-10,
                    f"2S = {two_s}, spin_orbital = {spin_orbital}",
                )
            su2.cleanup()
            u1.cleanup()

    def test_an_exported_chain_starts_a_new_session(self):
        """export_isometries() of a spin-adapted session is an SU(2) chain; trial_mps() of a new
        session takes it and ends within 1e-10 of the run that continues the exporting one. A
        session of the other symmetry refuses it."""
        a = self.session("export_a", 0)
        a.compute(M_SU2, 2, warmup_bond=16)
        iso = a.export_isometries()
        self.assertEqual(iso["sym"], "su2")
        e_cont, _ = a.project(M_SU2, 2)
        a.cleanup()
        b = self.session("export_b", 0)
        e, _ = b.trial_mps(iso, M_SU2, 2)
        b.cleanup()
        self.assertAlmostEqual(e, e_cont, delta=1e-10)
        self.assertAlmostEqual(e, self.e_u1, delta=1e-10)
        with self.assertRaisesRegex(
            RuntimeError, "an SU\\(2\\) one, this session is U\\(1\\)"
        ):
            self.session("export_u1", 0, sym="u1").trial_mps(iso, M_U1, 1)

    def test_determinants_of_the_uncoupled_state(self):
        """The leading determinants of the exported M = S member (singlet and triplet) against the
        U(1) solve of the same 2Sz and against pyscf's FCI vector: the same set, and the same
        coefficients with their relative signs once the overall sign is fixed on the largest."""
        from pyscf.fci import direct_spin1, spin_op

        from exa_dmrg.state import ci as ci_to_mps
        from exa_dmrg.state.mps import Mps

        cutoff = 1e-3

        def as_map(occ, coeff):
            return {
                "".join("0ab2"[x] for x in row): float(c) for row, c in zip(occ, coeff)
            }

        def aligned(got, want):
            lead = max(want, key=lambda k: abs(want[k]))
            sign = np.sign(got[lead] * want[lead])
            return {k: sign * v for k, v in got.items()}

        for two_s, nelec in ((0, (4, 4)), (2, (5, 3))):
            es, cs = direct_spin1.kernel(
                self.h1, self.g2, 8, nelec, ecore=self.ecore, nroots=2, conv_tol=1e-14
            )
            self.assertGreater(es[1] - es[0], 1e-6)  # one ground state of the sector
            self.assertAlmostEqual(
                spin_op.spin_square(cs[0], 8, nelec)[0],
                two_s / 2 * (two_s / 2 + 1),
                delta=1e-8,
            )
            dets = ci_to_mps.ci_to_dets(cs[0], 8, nelec, tol=cutoff)
            fci = as_map(*ci_to_mps.as_dets(dets, 8))
            got = {}
            for sym, m in (("su2", M_SU2), ("u1", M_U1)):
                # The solves converge to 1e-8: at looser residuals the S = 1 solve can return
                # only the states that are odd under C2(z), depending on GPU and thread count.
                s = self.session(
                    f"dets_{sym}_{two_s}", two_s, sym=sym, tuning={"dav_rtol": 1e-8}
                )
                e, _ = s.compute(m, 4, warmup_bond=16)
                self.assertAlmostEqual(e, es[0], delta=1e-8)
                got[sym] = as_map(*Mps.from_engine(s).dets(coeff_cutoff=cutoff))
                s.cleanup()
            for sym in ("su2", "u1"):
                self.assertEqual(set(got[sym]), set(fci), f"2S = {two_s}, {sym}")
                g = aligned(got[sym], fci)
                worst = max(abs(g[k] - fci[k]) for k in fci)
                self.assertLess(worst, 5e-6, f"2S = {two_s}, {sym} against FCI")
            g = aligned(got["su2"], got["u1"])
            self.assertLess(
                max(abs(g[k] - got["u1"][k]) for k in got["u1"]), 5e-6, f"2S = {two_s}"
            )


if __name__ == "__main__":
    unittest.main()
