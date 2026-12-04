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

"""The GEMM dump (COMPOP_GEMM_DUMP), its replay and the GEMM stages as CUDA graphs.

A run with the dump on gives the same energy, bit for bit, as without it; it writes one file per
executor of the selected sweep, bonds and rank; compop_gemm_replay reads a file and replays it on
the device: its rescheduled program batches like the executor, the grouped GEMMs reproduce the
batched result and the captured graph reproduces it bit for bit. A run with the GEMM stages as
CUDA graphs (matvec_graph, the default) gives the same energy, bit for bit, as one with direct calls.
"""

import glob
import os
import re
import subprocess
import tempfile

import numpy as np
import pytest
from _common import HAVE_COMPOP, HAVE_CUDA

pytestmark = pytest.mark.skipif(
    not (HAVE_CUDA and HAVE_COMPOP),
    reason="needs a CUDA device and an importable _core (GPU-only engine)",
)

NCAS, NELEC = 8, 8
BONDS = (1, 3)


def cell_integrals():
    from pyscf import ao2mo, gto, lib, mcscf, scf

    mol = gto.M(atom="N 0 0 0; N 0 0 1.12", basis="6-31g", verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.run()
    with lib.with_omp_threads(1):  # a threaded transform is not bit-reproducible
        mc = mcscf.CASCI(mf, NCAS, NELEC)
        h1, ecore = mc.get_h1eff()
        g2 = ao2mo.restore(1, mc.get_h2eff(), NCAS)
    return np.ascontiguousarray(h1), np.ascontiguousarray(g2), float(ecore)


@pytest.fixture(scope="module")
def ham():
    return cell_integrals()


def solve(ham, sym: str, tuning: dict) -> float:
    from exa_dmrg import _core as q

    h1, g2, ecore = ham
    kw = {"gpu": True, "gpu_device": 0, "profiling": 1, "tuning": tuning}
    if sym == "su2":
        kw["sym"] = "su2"
    drv = q.Dmrg(h1, g2, ecore, NELEC, 0, **kw)
    e, _ = drv.compute(max_bond=48, n_sweeps=4, warmup_bond=8, e_conv=0.0)
    return e


def replay_binary():
    from exa_dmrg import _core as q

    path = os.path.join(
        os.path.dirname(os.path.abspath(q.__file__)), "compop_gemm_replay"
    )
    return path if os.path.exists(path) else None


@pytest.mark.parametrize("sym", ["u1", pytest.param("su2", marks=pytest.mark.slow)])
def test_dump_changes_nothing_and_replays(ham, sym, monkeypatch):
    monkeypatch.setenv("COMPOP_GEMM_DUMP_BONDS", ",".join(str(b) for b in BONDS))
    e_off = solve(ham, sym, {})
    with tempfile.TemporaryDirectory() as tmp:
        monkeypatch.chdir(tmp)
        e_on = solve(ham, sym, {"gemm_dump": 3})
        files = sorted(glob.glob("gemm_s3_*.gdump"))
        assert e_on == e_off
        # sweep 3 is a forward half: one executor per selected bond on rank 0
        assert sorted(
            {re.match(r"gemm_s3_f(\d+)_r0_\d+\.gdump", f).group(1) for f in files}
        ) == [str(b) for b in BONDS]
        exe = replay_binary()
        if exe is None:
            pytest.skip("compop_gemm_replay was not built")
        out = subprocess.run(  # noqa: S603 -- the replay binary built next to _core
            [exe, files[-1], "--reps", "1", "--only", "sync,resched,grouped,graph"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert out.returncode == 0, out.stderr
        assert "applies" in out.stdout  # the run's measurement record
        rel = re.search(r"chunk-0 V vs batched: rel (\S+)", out.stdout)
        assert rel is not None and float(rel.group(1)) < 1e-12, out.stdout
        graph = re.search(
            r"one CUDA graph per pass .*U and V vs batched: (\d+) of \d+ values differ",
            out.stdout,
        )
        assert graph is not None and graph.group(1) == "0", out.stdout


@pytest.mark.parametrize("sym", ["u1", "su2"])
def test_graph_changes_nothing(ham, sym):
    assert solve(ham, sym, {}) == solve(ham, sym, {"matvec_graph": 0})
