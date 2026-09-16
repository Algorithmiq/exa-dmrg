#!/usr/bin/env python
"""Launcher plumbing: `local_rank()` and `launcher_size()` — the rank→GPU decision.

WHY THIS FILE EXISTS. Everything else that exercises more than one rank
(`pyscf_dmrgci_mpi2`, `twogpu_2rank`) runs 2 ranks on ONE node, because this box has one
node. But the single decision that differs between one node and many is made here, and it
is made from environment variables that a one-node run never sets to interesting values.

The distinction, concretely, for a 2-node x 2-GPU job:

    rank | global | LOCAL | correct device
    -----+--------+-------+----------------
      0  |   0    |   0   |   0   (node A)
      1  |   1    |   1   |   1   (node A)
      2  |   2    |   0   |   0   (node B)   <-- global rank would say 2: does not exist
      3  |   3    |   1   |   1   (node B)   <-- global rank would say 3: does not exist

`resolved_gpu_device()` returns `local_rank()`, so reading a GLOBAL rank variable here puts
every rank of every node after the first onto a device index that does not exist. The engine
does not fail on that — it warns and falls back to the default device, piling ranks onto card
0, which `_check_one_gpu_per_rank` documents as measured to HANG rather than run slowly. On a
cluster that is a wasted allocation with no diagnosis.

So these tests assert the variable NAMES and the local-vs-global distinction directly. That
is not a substitute for running on two nodes — see the module docstring of
`twogpu_2rank.py` for what is actually measured — but it is the part that can be gated here,
and it covers `SLURM_LOCALID`, which is what `srun --mpi=pmix` sets and which no test on
this machine has ever executed.

Needs no GPU, no MPI and no `_dmrg_qops`.
"""

import os
import unittest
from unittest import mock

from gpu_dmrg_scf import _resolve_comm, launcher_size, local_rank
from gpu_dmrg.utils import _layout_faults


def _env(**kw):
    """Replace the environment wholesale, so a variable this machine happens to set cannot
    leak in and decide a test's answer."""
    return mock.patch.dict(os.environ, kw, clear=True)


class LocalRankIsLocal(unittest.TestCase):
    """The whole multi-node question, in one assertion per launcher."""

    LAUNCHERS = ('OMPI_COMM_WORLD_LOCAL_RANK',   # OpenMPI / mpirun
                 'SLURM_LOCALID',                # srun, incl. --mpi=pmix
                 'MV2_COMM_WORLD_LOCAL_RANK',    # MVAPICH2
                 'MPI_LOCALRANKID')              # Intel MPI / Hydra

    def test_each_launcher_variable_is_read(self):
        for var in self.LAUNCHERS:
            with self.subTest(launcher=var), _env(**{var: '1'}):
                self.assertEqual(local_rank(), 1, '%s is not consulted' % var)

    def test_second_node_maps_to_a_device_that_exists(self):
        """Rank 2 of a 2-node x 2-GPU job. Local rank 0, so device 0 — the first card of
        ITS node. Reading the global rank would return 2 and select a nonexistent device."""
        for var, size_var in (('OMPI_COMM_WORLD_LOCAL_RANK', 'OMPI_COMM_WORLD_SIZE'),
                              ('SLURM_LOCALID', 'SLURM_NTASKS')):
            with self.subTest(launcher=var), _env(**{var: '0', size_var: '4'}):
                self.assertEqual(local_rank(), 0)
                self.assertEqual(launcher_size(), 4,
                                 'the job is still 4 ranks wide; only the DEVICE is local')

    def test_no_launcher_means_not_under_one(self):
        """-1, which `resolved_gpu_device` passes through as the engine's "runtime default".
        Deliberately not 0: 0 would be a claim about placement that a serial run has not
        made."""
        with _env():
            self.assertEqual(local_rank(), -1)

    def test_a_non_integer_value_does_not_crash_the_run(self):
        """Some launchers export empty or placeholder values. Falling through to the next
        variable is right; raising in `resolved_gpu_device` at construction time is not."""
        with _env(OMPI_COMM_WORLD_LOCAL_RANK='', SLURM_LOCALID='3'):
            self.assertEqual(local_rank(), 3)
        with _env(OMPI_COMM_WORLD_LOCAL_RANK='not-a-number'):
            self.assertEqual(local_rank(), -1)


class LauncherSize(unittest.TestCase):
    """`launcher_size()` gates the orbital sync, the integral broadcast and the 1-GPU-per-rank
    preflight. Under-reporting silently disables all three; over-reporting imports mpi4py in a
    serial run, which calls MPI_Init_thread and takes co-ownership of MPI_Finalize."""

    LAUNCHERS = ('OMPI_COMM_WORLD_SIZE',    # OpenMPI
                 'PMI_SIZE',                # PMI-1/2, Intel MPI, some srun builds
                 'SLURM_NTASKS',            # srun
                 'MV2_COMM_WORLD_SIZE')     # MVAPICH2

    def test_each_launcher_variable_is_read(self):
        for var in self.LAUNCHERS:
            with self.subTest(launcher=var), _env(**{var: '8'}):
                self.assertEqual(launcher_size(), 8, '%s is not consulted' % var)

    def test_no_launcher_reads_as_serial(self):
        with _env():
            self.assertEqual(launcher_size(), 1)

    def test_it_under_reports_rather_than_over_reports(self):
        """An unrecognised launcher must read as 1, restoring exactly the pre-broadcast
        behaviour, rather than assuming parallel and importing mpi4py under a launcher that
        never initialised MPI."""
        with _env(SOME_FUTURE_LAUNCHER_SIZE='4'):
            self.assertEqual(launcher_size(), 1)

    def test_zero_and_garbage_clamp_to_serial(self):
        for value in ('0', '-1', 'x'):
            with self.subTest(value=value), _env(OMPI_COMM_WORLD_SIZE=value):
                self.assertEqual(launcher_size(), 1)


class SerialNeverTouchesMPI(unittest.TestCase):
    """`_resolve_comm(None)` must answer "serial" from the environment ALONE. If it imported
    mpi4py first and asked, a serial run would pay MPI_Init_thread to discover it is serial —
    and would acquire a second owner of MPI_Finalize alongside the engine."""

    def test_no_launcher_resolves_to_none_without_importing_mpi4py(self):
        import sys
        with _env():
            # Poison the import: reaching for mpi4py here is the bug being gated.
            with mock.patch.dict(sys.modules, {'mpi4py': None}):
                self.assertIsNone(_resolve_comm(None))

    def test_an_explicit_size_one_communicator_is_serial_too(self):
        """A sub-communicator of size 1 — the documented way to run a single-rank reference
        inside a multi-rank job — must disable the collectives, not just shrink them."""
        class _Comm:
            def Get_size(self):
                return 1
        self.assertIsNone(_resolve_comm(_Comm()))

    def test_a_real_communicator_is_passed_through(self):
        class _Comm:
            def Get_size(self):
                return 2
        comm = _Comm()
        self.assertIs(_resolve_comm(comm), comm)


class LayoutFaults(unittest.TestCase):
    """`_layout_faults` — the classification behind the one-GPU-per-rank preflight.

    The collective around it needs MPI; this does not, and the classification is where the
    check can be wrong. Every case below is a launch that runs and hangs, so a fault missed
    here costs an allocation with no diagnosis.

    A peer is ``(rank, device, ndev, bus)``.
    """

    def test_a_clean_two_rank_node_has_no_faults(self):
        peers = [(0, 0, 2, '0000:1a:00.0'), (1, 1, 2, '0000:1b:00.0')]
        self.assertEqual(_layout_faults(peers, 2), ([], [], []))

    def test_an_ordinal_past_the_visible_set(self):
        peers = [(0, 0, 1, '0000:1a:00.0'), (1, 1, 1, '')]
        over, _, _ = _layout_faults(peers, 2)
        self.assertEqual([p[0] for p in over], [1])

    def test_two_ranks_on_one_card(self):
        """Ordinals differ, the card does not. Under CUDA_VISIBLE_DEVICES the ordinals are
        both 0 and only the bus id tells the two apart (issue #9)."""
        peers = [(0, 0, 2, '0000:1a:00.0'), (1, 0, 2, '0000:1a:00.0')]
        _, dup, _ = _layout_faults(peers, 2)
        self.assertEqual(dup, ['0000:1a:00.0'])

    def test_unresolved_devices_are_a_fault_not_a_clean_node(self):
        """device = -1 on every rank: no launcher variable to derive an ordinal from. The bus
        ids come back empty, so this used to fall through every filter and report a clean
        layout, after which the engine puts all of them on card 0."""
        peers = [(0, -1, 2, ''), (1, -1, 2, '')]
        over, dup, blind = _layout_faults(peers, 2)
        self.assertEqual((over, dup), ([], []))
        self.assertEqual([p[0] for p in blind], [0, 1])

    def test_a_driver_reporting_no_devices_is_a_fault_too(self):
        peers = [(0, 0, 0, ''), (1, 1, 0, '')]
        _, _, blind = _layout_faults(peers, 2)
        self.assertEqual([p[0] for p in blind], [0, 1])

    def test_a_lone_rank_cannot_share_a_card(self):
        """One rank on the node shares with nobody, so an unnamed card is not a fault: a
        single-rank run landing on the default device is the ordinary case."""
        self.assertEqual(_layout_faults([(0, -1, 0, '')], 1), ([], [], []))


if __name__ == '__main__':
    unittest.main()
