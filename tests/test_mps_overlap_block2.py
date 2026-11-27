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

"""`Dmrg.overlap` against block2's: the same two states, block2's number from its own contraction.

Both directions. Our runs go into block2 block by block (a pyblock2 MPS, then
`MPSTools.to_block2`), and block2 contracts them through the identity MPO. block2's own runs come
the other way as their full determinant lists (`get_csf_coefficients`, PySCF's convention) and
`Mps.from_ci`, and our engine contracts them.

A fixed relabelling of the determinant basis, a sign convention or a local state order, leaves an
overlap unchanged, so these checks do not depend on the two codes sharing conventions. They check
the contraction.

Needs block2, a CUDA device and the built extension; skips without them.
"""

import os
import sys
from collections import Counter

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import HAVE_COMPOP, HAVE_CUDA

from gpu_dmrg.state import ci as ci_to_mps
from gpu_dmrg.state import io as mps_io
from gpu_dmrg.state.mps import Mps

try:
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes

    HAVE_BLOCK2 = True
except ImportError:
    HAVE_BLOCK2 = False

pytestmark = pytest.mark.skipif(
    not (HAVE_BLOCK2 and HAVE_CUDA and HAVE_COMPOP),
    reason="needs block2, a CUDA device and an importable _core",
)

# One of each multiplicity, so a 2Sz != 0 target is contracted too.
CELLS = [
    ("h2o-singlet", "O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587", 0),
    ("nh-triplet", "N 0 0 0; H 0 0 1.04", 2),
]
OURS = {"d4-fwd": (4, 1), "d4-bwd": (4, 2), "d16-bwd": (16, 2)}
THEIRS = (4, 16)
TOL = 1e-10


def integrals(atom, spin):
    from pyscf import ao2mo, gto, lib, scf

    mol = gto.M(atom=atom, basis="sto-3g", spin=spin, verbose=0)
    mf = (scf.RHF(mol) if spin == 0 else scf.ROHF(mol)).run()
    norb = mf.mo_coeff.shape[1]
    # threaded integral transforms are not byte-reproducible
    with lib.with_omp_threads(1):
        h1e = np.ascontiguousarray(mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff)
        eri = np.ascontiguousarray(
            ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), norb)
        )
    return {
        "h1e": h1e,
        "eri": eri,
        "ecore": float(mol.energy_nuc()),
        "norb": norb,
        "n_elec": sum(mol.nelec),
        "two_sz": mol.nelec[0] - mol.nelec[1],
    }


def to_block2(mps, tag):
    """Our Mps as a block2 MPS: one block per (left sector, local state), labelled by the charge to
    the left of each bond, which is what pyblock2's MPS carries."""
    from block2 import SZ
    from pyblock2.algebra.core import MPS, SubTensor, Tensor
    from pyblock2.algebra.io import MPSTools

    n_tot, s_tot = mps.qtot
    k_last = mps.norb - 1

    def left(k, i):
        n, s = mps.bond_qs[k][i]
        return SZ(n_tot - n, s_tot - s, 0)

    tensors = []
    for k, t in enumerate(mps.tensors):
        blocks = []
        for n, (l0, l1), (r0, r1) in mps_io.blocks_of(
            mps.bond_qs[k], mps.bond_qs[k + 1]
        ):
            qm = SZ(*ci_to_mps.QLOC[n], 0)
            if k == 0:
                blocks.append(
                    SubTensor(
                        q_labels=(qm, left(k + 1, r0)), reduced=t[0:1, n, r0:r1].copy()
                    )
                )
            elif k == k_last:
                blocks.append(
                    SubTensor(
                        q_labels=(left(k, l0), qm), reduced=t[l0:l1, n, 0:1].copy()
                    )
                )
            else:
                red = t[l0:l1, n : n + 1, r0:r1].copy()
                blocks.append(
                    SubTensor(q_labels=(left(k, l0), qm, left(k + 1, r0)), reduced=red)
                )
        tensors.append(Tensor(blocks=blocks))
    basis = [Counter({SZ(*q, 0): 1 for q in ci_to_mps.QLOC}) for _ in range(mps.norb)]
    return MPSTools.to_block2(MPS(tensors=tensors), basis, center=0, tag=tag)


def from_block2(drv, ket, norb):
    """block2's MPS as an Mps, through every determinant it holds."""
    occ, vals = drv.get_csf_coefficients(ket, cutoff=1e-14, fci_conv=True, iprint=0)
    return Mps.from_ci(
        (np.asarray(occ, dtype=np.uint8), np.asarray(vals, dtype=float)), norb
    )


@pytest.fixture(scope="module", params=CELLS, ids=[c[0] for c in CELLS])
def case(request, tmp_path_factory):
    from gpu_dmrg import _core

    name, atom, spin = request.param
    c = integrals(atom, spin)
    runs = {}
    for key, (bond, sweeps) in OURS.items():
        s = _core.Dmrg(
            c["h1e"], c["eri"], c["ecore"], c["n_elec"], c["two_sz"], gpu=True
        )
        s.compute(bond, sweeps)
        runs[key] = s
    drv = DMRGDriver(
        scratch=str(tmp_path_factory.mktemp(f"b2-{name}")),
        symm_type=SymmetryTypes.SZ,
        n_threads=1,
    )
    drv.initialize_system(n_sites=c["norb"], n_elec=c["n_elec"], spin=c["two_sz"])
    mpo = drv.get_qc_mpo(h1e=c["h1e"], g2e=c["eri"], ecore=c["ecore"], iprint=0)
    theirs = {}
    for bond in THEIRS:
        ket = drv.get_random_mps(tag=f"B2-{bond}", bond_dim=bond, nroots=1)
        drv.dmrg(
            mpo,
            ket,
            n_sweeps=8,
            bond_dims=[bond] * 8,
            noises=[1e-4] * 4 + [0.0] * 4,
            thrds=[1e-10] * 8,
            iprint=0,
        )
        theirs[bond] = ket
    yield c, runs, drv, theirs
    for s in runs.values():
        s.cleanup()


@pytest.mark.parametrize(
    "a,b", [("d4-fwd", "d16-bwd"), ("d4-bwd", "d16-bwd"), ("d4-fwd", "d4-bwd")]
)
def test_block2_agrees_on_our_runs(case, a, b):
    _, runs, drv, _ = case
    ours = runs[a].overlap(runs[a], runs[b])
    bra = to_block2(Mps.from_engine(runs[a]), f"OURS-{a}")
    ket = to_block2(Mps.from_engine(runs[b]), f"OURS-{b}")
    theirs = drv.expectation(bra, drv.get_identity_mpo(), ket)
    assert abs(ours - theirs) < TOL, f"ours {ours:.12f}, block2 {theirs:.12f}"


def test_block2_agrees_on_a_run_against_itself(case):
    _, runs, drv, _ = case
    s = runs["d4-fwd"]
    m = to_block2(Mps.from_engine(s), "OURS-SELF")
    assert abs(drv.expectation(m, drv.get_identity_mpo(), m) - s.overlap(s, s)) < TOL


def test_we_agree_on_block2s_runs(case):
    c, runs, drv, theirs = case
    lo, hi = (from_block2(drv, theirs[d], c["norb"]) for d in THEIRS)
    want = drv.expectation(theirs[THEIRS[0]], drv.get_identity_mpo(), theirs[THEIRS[1]])
    assert abs(lo.overlap(hi) - want) < TOL, (
        f"ours {lo.overlap(hi):.12f}, block2 {want:.12f}"
    )
    assert (
        abs(runs["d4-fwd"].overlap(lo.export_state(), hi.export_state()) - want) < TOL
    )


def test_a_block2_run_against_one_of_ours(case):
    """Mixed: a block2 state and our run, against the dot product of their vectors."""
    c, runs, drv, theirs = case
    b2 = from_block2(drv, theirs[THEIRS[1]], c["norb"])
    want = float(
        b2.to_fcivec().ravel() @ Mps.from_engine(runs["d16-bwd"]).to_fcivec().ravel()
    )
    assert abs(b2.overlap(runs["d16-bwd"]) - want) < TOL
