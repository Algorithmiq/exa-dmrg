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

"""Skip predicates shared by the exa_dmrg.scf gates.

The engine is GPU-only by design, so every gate that actually solves must skip cleanly on
a machine with no card — the same discipline as the C++ `*_gpu` gates, which self-skip
rather than fail. `test_contract.py` needs neither a device nor a build and so uses none
of this.
"""

from __future__ import annotations

import ctypes
import re
import unittest


def cuda_device_count():
    """Number of visible CUDA devices, without importing the extension or spawning anything.

    Driver API rather than `nvidia-smi`: it respects CUDA_VISIBLE_DEVICES and needs no
    subprocess. Any failure means "no usable device", which is the safe answer for a skip.
    """
    try:
        lib = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return 0
    try:
        if lib.cuInit(0) != 0:
            return 0
        count = ctypes.c_int(0)
        if lib.cuDeviceGetCount(ctypes.byref(count)) != 0:
            return 0
    except (AttributeError, OSError):
        return 0
    else:
        return count.value


def compop_importable():
    try:
        # An actual import, not importlib.util.find_spec: a built-but-unloadable extension
        # (wrong CUDA, missing libmpi) must skip the gate too, and find_spec would say yes.
        from exa_dmrg import _core  # noqa: F401
    except ImportError:
        return False
    else:
        return True


# --------------------------------------------------- node-local device layout
#
# Every device claim is node-local. `cuda_device_count()` counts the cards this rank can reach
# on its own node, so comparing it against the global rank count is right only on one node: at
# 2 nodes x 2 GPUs `ndev >= SIZE` reads 2 >= 4 and the gate self-skips, and a global allgather
# of the resolved devices returns [0, 1, 0, 1] and calls a correct layout a duplicate.
# The engine's one-GPU-per-rank check (comm/gpu_layout.hpp) already splits on COMM_TYPE_SHARED; these
# two bring the gates in line with it.
#
# Both are collective on `comm` and free the node communicator, so callers cannot leak one.


def node_rank_count(comm):
    """How many ranks of `comm` share this rank's node."""
    from mpi4py import MPI

    node = comm.Split_type(MPI.COMM_TYPE_SHARED, comm.Get_rank())
    try:
        return node.Get_size()
    finally:
        node.Free()


def node_gather(comm, value):
    """`value` from every rank on this rank's node, in node-local rank order."""
    from mpi4py import MPI

    node = comm.Split_type(MPI.COMM_TYPE_SHARED, comm.Get_rank())
    try:
        return node.allgather(value)
    finally:
        node.Free()


def device_bus(device):
    """PCI bus id of the card `device` names (the runtime default card for -1)."""
    from exa_dmrg import _core

    return _core.gpu_pci_bus_id(max(device, 0))


def one_card_per_rank(comm):
    """Whether every rank on this rank's node can run on a card of its own.

    The two layouts the engine's device choice accepts: every rank sees at least as many cards
    as the node has ranks, or each rank is masked to one card and the cards differ. Collective
    on `comm`; the answer is per node, so callers reduce it over `comm` for a unanimous skip.
    """
    ndev = cuda_device_count()
    bus = device_bus(0) if ndev >= 1 and compop_importable() else ""
    claims = node_gather(comm, (ndev, bus))
    if any(n < 1 or not b for n, b in claims):
        return False
    return all(n >= len(claims) for n, _ in claims) or len(
        {b for _, b in claims}
    ) == len(claims)


HAVE_CUDA = cuda_device_count() > 0
HAVE_COMPOP = compop_importable()

# The spin-adapted (sym='su2') mode solves on the host unless a device is present, so its gates
# need the extension but no device.
requires_engine_cpu = unittest.skipUnless(HAVE_COMPOP, "needs an importable _core")

requires_engine = unittest.skipUnless(
    HAVE_CUDA and HAVE_COMPOP,
    "needs a CUDA device and an importable _core (GPU-only engine; the CPU path is "
    "not a valid stand-in — its energies differ)",
)


# --------------------------------------------------- shared measurement assertions
#
# The restricted and unrestricted gates check the same physics through two different
# integral/RDM conventions, so the conventions live here once rather than in each file.


def is_unrestricted(mc):
    """How PySCF itself decides: `ncore` is an int for CASCI/CASSCF, a pair for U*."""
    import numpy as np

    return not isinstance(mc.ncore, (int, np.integer))


def rdm_energy_residual(mc):
    """|E_rec - E| from the measured RDMs — the oracle-free self-consistency check.

    `Sum h.gamma + 1/2 Sum g.Gamma + ecore == E` is a documented engine invariant
    (docs/content/docs/api.mdx). It needs no reference wavefunction, which is what makes it usable at
    active-space sizes where no oracle exists, and it is the only check that catches every
    retained state that is not the one the energy belongs to — <S^2> and the entropies do not.

    Both conventions, because the unrestricted path never spin-traces: UCASSCF uses
    `make_rdm12s` exclusively (umc1step.py:262). The spin-resolved expression is

        E = h_a.g_a + h_b.g_b + 1/2 g_aa.G_aa + 1/2 g_bb.G_bb + g_ab.G_ab + ecore

    where the ab block carries coefficient 1, not 1/2: G_ba is its transpose, so 2 x 1/2.
    """
    import numpy as np
    from pyscf import ao2mo

    sol, norb = mc.fcisolver, mc.ncas
    h1e, ecore = mc.get_h1eff()
    g2e = mc.get_h2eff()
    if is_unrestricted(mc):
        (d1a, d1b), (d2aa, d2ab, d2bb) = sol.make_rdm12s(mc.ci, norb, mc.nelecas)
        e_rec = (
            np.einsum("pq,pq->", h1e[0], d1a)
            + np.einsum("pq,pq->", h1e[1], d1b)
            + 0.5 * np.einsum("pqrs,pqrs->", g2e[0], d2aa)
            + 0.5 * np.einsum("pqrs,pqrs->", g2e[2], d2bb)
            + np.einsum("pqrs,pqrs->", g2e[1], d2ab)
            + float(ecore)
        )
    else:
        dm1, dm2 = sol.make_rdm12(mc.ci, norb, mc.nelecas)
        e_rec = (
            np.einsum("pq,pq->", h1e, dm1)
            + 0.5 * np.einsum("pqrs,pqrs->", ao2mo.restore(1, g2e, norb), dm2)
            + float(ecore)
        )
    return abs(e_rec - mc.e_tot)


def rdm_tolerance(mc, floor=1e-9, dw_factor=50.0):
    """The invariant must be dw-AWARE: a truncated MPS is only self-consistent to O(dw)
    (the residual is 2-4x dw over five decades of dw), so a flat tolerance would flag ordinary
    truncation as a defect. The defect's signature is dw == 0 with a Ha-scale residual."""
    return max(floor, dw_factor * (mc.fcisolver.discarded_weight() or 0.0))


def exact_spin_square(mc):
    """⟨S²⟩ of a PySCF U-CAS object that holds a dense CI vector, core included.

    The CI vector goes over the core and active orbitals of each spin, core first, and
    `fci.spin_op.spin_square` takes the full occupied MOs and the AO overlap. Nothing is split
    into core and active, so this checks `spin_square`'s three parts independently.
    """
    import numpy as np
    from pyscf import fci
    from pyscf.fci import cistring

    ncore, ncas = mc.ncore, mc.ncas
    n = max(ncore) + ncas
    nelec = tuple(nc + ne for nc, ne in zip(ncore, mc.nelecas))
    addr = []
    for nc, ne in zip(ncore, mc.nelecas):
        strings = cistring.make_strings(range(ncas), ne)
        addr.append(cistring.strs2addr(n, ne + nc, (strings << nc) | ((1 << nc) - 1)))
    civec = np.zeros([cistring.num_strings(n, ne) for ne in nelec])
    civec[np.ix_(*addr)] = mc.ci
    mo = tuple(c[:, :n] for c in mc.mo_coeff)
    return fci.spin_op.spin_square(
        civec, n, nelec, mo_coeff=mo, ovlp=mc._scf.get_ovlp()
    )[0]


def max_memory_with_headroom(headroom_mb: float = 4000.0) -> float:
    """A CASSCF `max_memory` in MB: what the process holds now, plus `headroom_mb`.

    PySCF's UCASSCF compares `max_memory` with the resident memory of the whole process
    (`mcscf/umc_ao2mo.py`), not with what it allocates, and raises ".max_memory not enough"
    when the process holds nine tenths of it. A pytest run holds what the tests before it left
    allocated, so the default of 4000 MB fails or passes depending on which tests ran first.

    Args:
        headroom_mb: The memory the CASSCF may allocate on top of what the process holds.

    Returns:
        The value to set as `max_memory` on the CASSCF object.
    """
    from pyscf import lib

    return lib.current_memory()[0] + headroom_mb


def engine_notices(err: str) -> list[str]:
    """The engine's lines in a captured stderr that are not warnings.

    An engine line starts with a tag such as `[compop]` or `[mem-plan]`. MPI libraries and Python
    print lines of their own, which are left out.
    """
    return [
        line
        for line in err.splitlines()
        if re.match(r"\s*\[[A-Za-z][\w-]*\]", line) and "warning" not in line.lower()
    ]


def binary_entropy(n):
    """-n ln n - (1-n) ln(1-n), elementwise and safe at the endpoints."""
    import numpy as np

    n = np.clip(np.asarray(n, dtype=float), 1e-300, 1.0 - 1e-16)
    return -(n * np.log(n) + (1.0 - n) * np.log1p(-n))


def assert_entanglement_consistent(case, mc, atol=1e-10):
    """The entropy family against the RDMs and against its own structural bounds.

    The load-bearing one is the FIRST check. For any number-conserving state the
    one-spin-orbital reduced density matrix is `diag(1-n, n)`, so each spin-orbital entropy
    must equal the binary entropy of the matching `make_rdm1s` diagonal. That ties the
    entropy pass to the RDM pass, and it is the only assertion here with teeth: every
    structural bound below also holds on a run where the RDMs are wrong, so they cannot
    detect it.
    """
    import numpy as np

    sol, norb = mc.fcisolver, mc.ncas
    s1 = np.asarray(sol.orbital_entropy(), dtype=float)
    s1s = np.asarray(sol.spin_orbital_entropy(), dtype=float)
    d1a, d1b = sol.make_rdm1s(mc.ci, norb, mc.nelecas)

    case.assertEqual(s1.shape, (norb,))
    case.assertEqual(s1s.shape, (2 * norb,))
    want = np.empty(2 * norb)
    want[0::2] = binary_entropy(np.diag(d1a))  # index i*2+s, s = 0 is alpha
    want[1::2] = binary_entropy(np.diag(d1b))
    np.testing.assert_allclose(
        s1s,
        want,
        atol=atol,
        rtol=0,
        err_msg="spin-orbital entropy disagrees with the binary entropy of the 1-RDM "
        "diagonal — the entropy pass and the RDM pass have diverged",
    )

    # Structural bounds: ln 4 states per spatial orbital, ln 2 per spin orbital.
    case.assertGreaterEqual(s1.min(), -atol)
    case.assertLessEqual(s1.max(), np.log(4.0) + atol)
    case.assertGreaterEqual(s1s.min(), -atol)
    case.assertLessEqual(s1s.max(), np.log(2.0) + atol)

    for spin_orbital, dim in ((False, norb), (True, 2 * norb)):
        mi = np.asarray(sol.mutual_information(spin_orbital=spin_orbital), dtype=float)
        case.assertEqual(mi.shape, (dim, dim))
        np.testing.assert_allclose(np.diag(mi), 0.0, atol=atol, rtol=0)
        np.testing.assert_allclose(mi, mi.T, atol=atol, rtol=0)
        case.assertGreaterEqual(mi.min(), -atol)  # subadditivity
