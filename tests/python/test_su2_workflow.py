"""The spin-adapted session on the shared run: resume, saves and trial starts (``sym='su2'``).

N2/6-31G CAS(8,8) on RHF orbitals, lossless at 128 multiplets (256 U(1) states), so every start
reaches the exact energy and the U(1) engine's lossless run is the reference:

- a resume continues the alternation of the retained state: it starts opposite to the half the
  state ended on, which the gauge of the exported state shows;
- the environment chain of save_isometries() and the system chain of a checkpoint after a forward
  half each start a new session (trial_isometries) that ends within 1e-10 of the run that
  continues the saved one, in core and out of core.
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
        import _compop

        kw.setdefault("gpu", False)
        return _compop.Dmrg(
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
            self.assertEqual(s.export_state()["gauge"], "right" if ended == "left" else "left")
            self.assertAlmostEqual(ep, self.e_u1, delta=1e-10)
            s.cleanup()

    def check_saves(self, ooc):
        tag = "ooc" if ooc else "ram"
        ckpt = os.path.join(self.tmp.name, "ckpt_" + tag)
        env = os.path.join(self.tmp.name, "env_" + tag)
        a = self.session("a_" + tag, 0, ooc=ooc)
        a.set_checkpoint(ckpt)
        a.compute(M_SU2, 3, warmup_bond=16)  # forward, backward, forward: the checkpoint is the system chain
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
            self.assertEqual(b.export_state()["gauge"], "left" if side == "sys" else "right")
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
        with self.assertRaisesRegex(RuntimeError, "a U\\(1\\) chain, this session is SU\\(2\\)"):
            self.session("load_su2", 0).trial_isometries(env, M_SU2, 1)


if __name__ == "__main__":
    unittest.main()
