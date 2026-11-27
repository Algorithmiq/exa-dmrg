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

"""`unrestricted_FCIDUMP` — does the file say what the integrals said?

This writer is the outbound half of the starting-guess path: an
active space leaves here as a file and comes back as an SCI wavefunction that starts the
sweep. Its whole difficulty is one function, `_interleaved` — SBD's `_UHF` build reads
spin-orbital labels that alternate spin every index (1,2 = orbital 0 alpha/beta; 3,4 =
orbital 1 alpha/beta), *not* the contiguous alpha-block-then-beta-block layout Qiskit and
most other writers emit.

Nothing structural catches getting that wrong. Both conventions produce a well-formed
FCIDUMP of identical length holding identical values, differing only in which label each
value carries; the consumer parses it happily and answers wrongly. That is the same silent
class that threatens the SCI→MPS sign convention, and it wants the same
answer: an energy-or-round-trip check, because shape checks cannot see it.

So the gate is a round trip through an **independent** parser — one that places each value
by permutational symmetry rather than by replaying the writer's loop bounds, so a wrong
bound in the writer cannot cancel against the same wrong bound in the reader.

Needs no GPU and no `_core`: this is pure file format, so it runs everywhere, like
`test_contract.py`.
"""

import os
import re
import tempfile
import unittest

import numpy as np

from gpu_dmrg.fcidump import TOL, _interleaved, unrestricted_FCIDUMP

# --------------------------------------------------------------- independent reader
#
# Deliberately NOT shaped like the writer. The writer walks canonical index ranges and
# emits whatever it lands on; this reads whatever labels are on the line and expands them
# through the permutational symmetry the block is entitled to. The two agree only if the
# labels are right.


def _decode(idx):
    """FCIDUMP label -> (spatial orbital, spin), inverting `_interleaved`."""
    return (idx - 1) // 2, (idx - 1) % 2


def _parse(path, ncas):
    """Reconstruct dense `(h1_a, h1_b)`, `(g_aa, g_ab, g_bb)` and the core energy.

    Returns the reconstruction plus the list of any lines whose spin pattern is not one
    the format allows — an aa/bb block must be uniform in spin and the mixed block must be
    exactly (alpha, alpha | beta, beta), so anything else is a writer bug and is surfaced
    rather than quietly ignored.
    """
    h1 = [np.zeros((ncas, ncas)), np.zeros((ncas, ncas))]
    g = {
        "aa": np.zeros((ncas,) * 4),
        "ab": np.zeros((ncas,) * 4),
        "bb": np.zeros((ncas,) * 4),
    }
    ecore = None
    stray = []

    with open(path) as fh:
        lines = fh.readlines()

    head = "".join(lines[:2])
    body = lines[2:]
    assert "&END" in head, "header did not terminate in the first two lines: %r" % head

    for line in body:
        parts = line.split()
        if not parts:
            continue
        val = float(parts[0])
        i, j, k, l = (int(x) for x in parts[1:5])  # noqa: E741 -- the FCIDUMP's own ijkl

        if i == j == k == l == 0:
            ecore = val
            continue

        if k == 0 and l == 0:  # one-body
            (p, sp), (q, sq) = _decode(i), _decode(j)
            if sp != sq:
                stray.append(line.rstrip())
                continue
            h1[sp][p, q] = h1[sp][q, p] = val
            continue

        (p, sp), (q, sq), (r, sr), (s, ss) = (_decode(x) for x in (i, j, k, l))
        if sp == sq == sr == ss == 0:
            block, eightfold = "aa", True
        elif sp == sq == sr == ss == 1:
            block, eightfold = "bb", True
        elif (sp, sq, sr, ss) == (0, 0, 1, 1):
            block, eightfold = "ab", False
        else:
            stray.append(line.rstrip())
            continue

        tgt = g[block]
        for a, b in ((p, q), (q, p)):
            for c, d in ((r, s), (s, r)):
                tgt[a, b, c, d] = val
                if eightfold:  # (pq|rs) == (rs|pq): same-spin only
                    tgt[c, d, a, b] = val

    return (h1[0], h1[1]), (g["aa"], g["ab"], g["bb"]), ecore, stray


def _header(path):
    with open(path) as fh:
        text = fh.readline()
    got = dict(re.findall(r"(NORB|NELEC|MS2)=\s*(-?\d+)", text))
    return {k: int(v) for k, v in got.items()}


# ------------------------------------------------------------------- test integrals


def _sym(rng, n):
    a = rng.standard_normal((n, n))
    return a + a.T


def _eri(rng, n, naux, other=None):
    """Dense ERI from Cholesky-like factors.

    With one factor the result is exactly 8-fold symmetric — `(pq|rs)` and `(rs|pq)` are
    the same sum in the same order, so they agree bit-for-bit, not just to tolerance, which
    is what `ao2mo.restore(8, ...)` needs. With two different factors it keeps only the
    within-pair 4-fold symmetry, which is the most an alpha-beta block has.

    Dense on purpose: every one of the n**4 entries is nonzero, so a transposed or
    off-by-one index cannot hide behind a structural zero the way it could with real
    molecular integrals.
    """
    left = rng.standard_normal((n, n, naux))
    left = left + left.transpose(1, 0, 2)
    right = left if other is None else other
    return np.einsum("pqP,rsP->pqrs", left, right)


def _factor(rng, n, naux):
    f = rng.standard_normal((n, n, naux))
    return f + f.transpose(1, 0, 2)


class SyntheticRoundTrip(unittest.TestCase):
    """Dense random integrals with the exact symmetry each block is entitled to, so every
    index combination is exercised and the alpha/beta blocks are mutually distinguishable
    (independent factors ⇒ `g_ab[p,q,r,s] != g_ab[r,s,p,q]`, so swapping which pair is
    alpha is detectable, and `h1_a != h1_b`, `g_aa != g_bb` likewise)."""

    NCAS = 5
    NELEC = (3, 2)

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(20260814)
        n = cls.NCAS
        cls.h1 = (_sym(rng, n), _sym(rng, n))
        cls.g = (
            _eri(rng, n, 6),
            _eri(rng, n, 6, other=_factor(rng, n, 6)),
            _eri(rng, n, 6),
        )
        cls.ecore = -7.25

        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = os.path.join(cls.tmp.name, "synthetic.FCIDUMP")
        unrestricted_FCIDUMP(cls.h1, cls.g, cls.NELEC, cls.path, h0=cls.ecore)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_no_stray_spin_patterns(self):
        *_, stray = _parse(self.path, self.NCAS)
        self.assertEqual(
            stray, [], "lines with a spin pattern the format does not allow"
        )

    def test_one_body_blocks_round_trip(self):
        (a, b), _, _, _ = _parse(self.path, self.NCAS)
        np.testing.assert_allclose(a, self.h1[0], atol=1e-13)
        np.testing.assert_allclose(b, self.h1[1], atol=1e-13)

    def test_two_body_blocks_round_trip(self):
        _, (aa, ab, bb), _, _ = _parse(self.path, self.NCAS)
        np.testing.assert_allclose(aa, self.g[0], atol=1e-13)
        np.testing.assert_allclose(ab, self.g[1], atol=1e-13)
        np.testing.assert_allclose(bb, self.g[2], atol=1e-13)

    def test_alpha_and_beta_are_not_interchanged(self):
        """The round trip above already fails if aa/bb or the ab pairs are swapped — but
        only because the fixtures are distinguishable. Assert that premise, so this file
        cannot be weakened later by making the blocks accidentally equal."""
        self.assertGreater(abs(self.h1[0] - self.h1[1]).max(), 1e-3)
        self.assertGreater(abs(self.g[0] - self.g[2]).max(), 1e-3)
        self.assertGreater(abs(self.g[1] - self.g[1].transpose(2, 3, 0, 1)).max(), 1e-3)

    def test_core_energy_round_trips(self):
        *_, ecore, _ = _parse(self.path, self.NCAS)
        self.assertAlmostEqual(ecore, self.ecore, places=12)

    def test_header(self):
        got = _header(self.path)
        self.assertEqual(got["NORB"], self.NCAS, "NORB is the SPATIAL orbital count")
        self.assertEqual(got["NELEC"], sum(self.NELEC))
        self.assertEqual(got["MS2"], self.NELEC[0] - self.NELEC[1])


class TheIndexConvention(unittest.TestCase):
    """Pin the convention itself, separately from the round trip.

    The round trip is self-consistent: reader and writer share `_interleaved`, so if the
    convention were changed wholesale both would move together and every test above would
    still pass while SBD read garbage. These assertions are the ones that would fail."""

    def test_interleaved_not_block(self):
        self.assertEqual(_interleaved(0, 0), 1)  # orbital 0 alpha
        self.assertEqual(_interleaved(0, 1), 2)  # orbital 0 BETA, not orbital 1 alpha
        self.assertEqual(_interleaved(1, 0), 3)
        self.assertEqual(_interleaved(1, 1), 4)

    def test_sbd_can_invert_it(self):
        """SBD subtracts 1 from the raw label and recovers `spin = idx % 2`,
        `spatial = idx / 2` (`include/sbd/chemistry/basic/integrals.h`)."""
        for p in range(6):
            for spin in (0, 1):
                idx = _interleaved(p, spin) - 1
                self.assertEqual((idx // 2, idx % 2), (p, spin))

    def test_labels_are_one_indexed_and_contiguous(self):
        """No gaps and no zero: 0 is the format's "absent index" marker, so a spin orbital
        colliding with it would be read as a one-body or core line."""
        labels = sorted(_interleaved(p, s) for p in range(4) for s in (0, 1))
        self.assertEqual(labels, list(range(1, 9)))


class PyscfActiveSpace(unittest.TestCase):
    """The real inbound shape: exactly what `UCASCI.get_h1eff()` / `get_h2eff()` hand over,
    which is also exactly what the solver itself consumes (`gpu_dmrg_scf._normalize_integrals`,
    the unrestricted branch). This
    is the pairing that matters — it gates that no reshaping or `ao2mo.restore` step is
    needed between pyscf's active space and this writer."""

    NCAS = 4
    NELEC = (3, 2)

    @classmethod
    def setUpClass(cls):
        from pyscf import gto, mcscf, scf

        mol = gto.M(atom="O 0 0 0; H 0 0 0.97", basis="sto-3g", spin=1, verbose=0)
        mf = scf.UHF(mol)
        mf.conv_tol = 1e-12
        mf.run()
        mc = mcscf.UCASCI(mf, cls.NCAS, cls.NELEC)
        cls.h1, cls.ecore = mc.get_h1eff()
        cls.g = mc.get_h2eff()

        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = os.path.join(cls.tmp.name, "oh.FCIDUMP")
        unrestricted_FCIDUMP(cls.h1, cls.g, cls.NELEC, cls.path, h0=cls.ecore)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_round_trips(self):
        (a, b), (aa, ab, bb), ecore, stray = _parse(self.path, self.NCAS)
        self.assertEqual(stray, [])
        np.testing.assert_allclose(a, self.h1[0], atol=1e-13)
        np.testing.assert_allclose(b, self.h1[1], atol=1e-13)
        np.testing.assert_allclose(aa, self.g[0], atol=1e-13)
        np.testing.assert_allclose(ab, self.g[1], atol=1e-13)
        np.testing.assert_allclose(bb, self.g[2], atol=1e-13)
        self.assertAlmostEqual(ecore, self.ecore, places=12)

    def test_pyscf_hands_over_dense_chemist_blocks(self):
        """`get_h2eff` on the unrestricted path already does the `restore(1)`, so all three
        blocks arrive dense and `norb**4`. If pyscf ever changes that, the writer's own
        `restore(8)`/`restore(4)` calls would be fed the wrong shape — fail here, loudly,
        rather than in the file."""
        for blk in self.g:
            self.assertEqual(blk.shape, (self.NCAS,) * 4)
        for blk in self.h1:
            self.assertEqual(blk.shape, (self.NCAS,) * 2)


class Rejections(unittest.TestCase):
    """The tuple arities are checked because the failure is otherwise a confusing unpack
    error deep inside the writer, after the output file has already been created."""

    def setUp(self):
        rng = np.random.default_rng(3)
        self.h1 = (_sym(rng, 3), _sym(rng, 3))
        self.g = (
            _eri(rng, 3, 4),
            _eri(rng, 3, 4, other=_factor(rng, 3, 4)),
            _eri(rng, 3, 4),
        )
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "x.FCIDUMP")

    def tearDown(self):
        self.tmp.cleanup()

    def test_one_body_arity(self):
        with self.assertRaises(TypeError):
            unrestricted_FCIDUMP((self.h1[0],), self.g, (2, 1), self.path)

    def test_two_body_arity(self):
        with self.assertRaises(TypeError):
            unrestricted_FCIDUMP(self.h1, self.g[:2], (2, 1), self.path)


class Tolerance(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        self.h1 = (_sym(rng, 3), _sym(rng, 3))
        self.g = (
            _eri(rng, 3, 4),
            _eri(rng, 3, 4, other=_factor(rng, 3, 4)),
            _eri(rng, 3, 4),
        )
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, tol):
        path = os.path.join(self.tmp.name, "tol%g.FCIDUMP" % tol)
        unrestricted_FCIDUMP(self.h1, self.g, (2, 1), path, h0=-1.5, tol=tol)
        with open(path) as fh:
            return [ln for ln in fh.readlines()[2:] if ln.strip()]

    def test_default_keeps_everything(self):
        self.assertGreater(len(self._write(TOL)), 1)

    def test_large_tolerance_drops_integrals_but_never_the_core_energy(self):
        """The core energy is written unconditionally — it is not an integral and dropping
        it would silently shift every energy the consumer reports."""
        kept = self._write(1e9)
        self.assertEqual(len(kept), 1)
        self.assertAlmostEqual(float(kept[0].split()[0]), -1.5, places=12)


if __name__ == "__main__":
    unittest.main()
