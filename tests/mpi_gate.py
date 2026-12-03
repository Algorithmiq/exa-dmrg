#!/usr/bin/env python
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

"""Launch a multi-rank gate, or skip with a reason the reader can act on.

    python mpi_gate.py --np 2 -- <cmd...>                    one node, via mpirun
    python mpi_gate.py --np 8 --nodes 2 -- <cmd...>          across nodes, via srun or a hostfile

Every multi-rank gate in cpp/tests/CMakeLists.txt goes through this. It does three things:

1. Skips instead of failing when the launcher does not work. `mpirun` present is not `mpirun`
   working: inside a Slurm allocation OpenMPI selects its Slurm RAS/PLM and then, from inside a
   container, cannot read the allocation, dying in ras_base_allocate.c before any test code
   runs. That is a broken launcher, not a failing gate, so it skips.

2. Bounds the run, so a deadlock fails in minutes instead of sitting on ctest's 1500 s default.
   A rank that skips a collective the others run (one that owns none of the P/Q outputs, say)
   deadlocks rather than crashing, so a timeout is always a failure, never a skip.

3. Lets a gate ask for more than one node (--nodes), and say why it cannot have one.
   `mpirun -n 2` cannot span a node boundary, so a single-node gate cannot see a deadlock or a
   wrong energy that appears only across nodes.

Multi-node is not tied to one batch system. Two mechanisms cover the field: a resource-manager
launcher that knows the allocation on its own (srun), and a hostfile handed to mpirun or mpiexec,
which is what PBS, LSF and a bare cluster provide (EXA_DMRG_TEST_HOSTFILE names one directly). The
candidates are probed in order, so a site whose flag spellings differ falls through to the next
rather than failing the gate, and EXA_DMRG_TEST_MULTINODE=srun|hostfile forces one.

It still usually skips, because a cross-node layout has to be created from outside a container
(`srun` wraps `singularity exec`, and an image ships no Slurm client), so a gate running inside
the image cannot make one. The launch that works is in tests/multinode/, from a batch script.

The probe launches `true`, so it catches anything that fails before user code: a missing or
misconfigured launcher, the RAS/PLM case, a layout the allocation cannot satisfy. It does not
call MPI_Init, so a transport that only fails there reaches the gate as a failure rather than a
skip, which is the right side to err on.
"""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys

# Skips print this so ctest's SKIP_REGULAR_EXPRESSION reports them as Skipped: a self-skipping
# gate must not be counted as a pass. "SKIP:" first, as the commands print it when they skip by
# themselves; exa_dmrg_mpi_gate in cpp/tests/CMakeLists.txt matches the whole marker.
SKIP = "SKIP: mpi_gate:"


def skip(reason):
    print("%s %s" % (SKIP, reason), flush=True)
    return 0


def _int_env(*names):
    for name in names:
        try:
            return int(os.environ[name])
        except (KeyError, ValueError):
            continue
    return 0


# Where a batch system leaves the list of nodes this job owns, one host per line. Checked in
# order, and EXA_DMRG_TEST_HOSTFILE first so a site with none of the others can still say what to use.
HOSTFILE_ENV = (
    "EXA_DMRG_TEST_HOSTFILE",
    "PBS_NODEFILE",
    "LSB_DJOB_HOSTFILE",
    "HOSTFILE",
)

# Node counts the same systems export, for the case where the hostfile is absent but a count is
# not. Slurm exports a count and a compressed nodelist that only `scontrol` can expand, which is
# one reason the Slurm path uses srun rather than a hostfile.
NODECOUNT_ENV = ("SLURM_JOB_NUM_NODES", "SLURM_NNODES", "PBS_NUM_NODES", "NHOSTS")


def hostfile():
    """(path, source variable) of a hostfile listing this job's nodes, or (None, None)."""
    for name in HOSTFILE_ENV:
        path = os.environ.get(name)
        if path and os.path.exists(path):
            return path, name
    return None, None


def hosts_in(path):
    """The distinct hostnames in a hostfile. One per line, possibly with trailing slot fields."""
    try:
        with open(path) as fh:
            return sorted(
                {ln.split()[0] for ln in fh if ln.strip() and not ln.startswith("#")}
            )
    except OSError:
        return []


def node_count():
    """How many nodes this job owns, from a hostfile if there is one, else from a count."""
    path, _ = hostfile()
    if path:
        found = len(hosts_in(path))
        if found:
            return found
    return _int_env(*NODECOUNT_ENV)


def in_slurm_step():
    """Whether this process is already inside an srun step, which srun must not be nested in.

    Keyed off srun's own comm endpoint rather than SLURM_STEP_ID. srun sets SLURM_STEP_ID plus
    the endpoint. slurmd launches the batch step, so the endpoint cannot appear there, whereas
    SLURM_STEP_ID may: a site that exports it in the batch step would make the gate skip from
    the place it is meant to be run.
    """
    return bool(
        os.environ.get("SLURM_STEP_LAUNCHER_PORT")
        or os.environ.get("SLURM_SRUN_COMM_HOST")
    )


def multinode_launches(np_, nodes, launcher):
    """Candidate launcher argvs for `np_` ranks over `nodes` nodes, best first.

    Not tied to one batch system. Two mechanisms cover the field: a resource-manager launcher
    that knows the allocation on its own (srun), and a hostfile handed to mpirun/mpiexec, which
    is what PBS, LSF and a bare cluster provide. Whichever candidates are possible here are
    returned in preference order and probed by the caller, so a site whose flag spellings differ
    falls through to the next rather than failing the gate.

    EXA_DMRG_TEST_MULTINODE=srun|hostfile forces one mechanism.
    """
    want = os.environ.get("EXA_DMRG_TEST_MULTINODE", "").strip().lower()
    per_node = -(-np_ // nodes)  # ceil, so an uneven split still fills
    out = []

    # srun first where it applies: on a Slurm site the layout has to come from outside the
    # container, and srun is the only thing that can make one there.
    if (
        want in ("", "srun")
        and shutil.which("srun")
        and _int_env("SLURM_JOB_NUM_NODES", "SLURM_NNODES") >= nodes
        and not in_slurm_step()
    ):
        srun = [
            "srun",
            "--nodes=%d" % nodes,
            "--ntasks=%d" % np_,
            "--ntasks-per-node=%d" % per_node,
            "--label",
        ]
        # Site-specific and overridable; an empty value asks srun for its own default rather than
        # forcing a PMI flavour that may not be built in.
        pmi = os.environ.get("EXA_DMRG_TEST_SRUN_MPI", "pmix_v3")
        out.append(srun + (["--mpi=%s" % pmi] if pmi else []))

    path, _ = hostfile()
    if want in ("", "hostfile") and path and len(hosts_in(path)) >= nodes:
        mpi = launcher or shutil.which("mpirun") or shutil.which("mpiexec")
        if mpi:
            # OpenMPI, then MPICH/Intel, then the flags every launcher takes. Placement matters:
            # without it a launcher is free to pack every rank onto the first node, which is the
            # single-node layout the gate already has.
            out.append(
                [
                    mpi,
                    "-np",
                    str(np_),
                    "--hostfile",
                    path,
                    "--map-by",
                    "ppr:%d:node" % per_node,
                    "--bind-to",
                    "none",
                ]
            )
            out.append([mpi, "-n", str(np_), "-f", path, "-ppn", str(per_node)])
            out.append([mpi, "-np", str(np_), "--hostfile", path])
    return out


def multinode_skip_reason(nodes):
    """Why no cross-node launch can be built here, for the skip message."""
    have = node_count()
    if have and have < nodes:
        return "this job owns %d node(s) and the gate needs %d" % (have, nodes)
    if in_slurm_step():
        return (
            "already inside an srun step, and nesting one would deadlock on the step "
            "allocation. Run ctest from the batch script itself, not under srun"
        )
    if not have:
        return (
            "no allocation to reach a second node with: none of %s names a hostfile and "
            "none of %s a node count. Launch multi-node from outside the suite instead, "
            "see tests/multinode/" % ("/".join(HOSTFILE_ENV), "/".join(NODECOUNT_ENV))
        )
    return (
        "no usable multi-node launcher: srun is absent or unusable here and no hostfile is "
        "exported (%s), so mpirun cannot be told which nodes to use. See tests/multinode/"
        % "/".join(HOSTFILE_ENV)
    )


# Not retried without --mpi: on some sites srun's default starts each rank as its own size-1 job,
# which a `true` probe cannot see.
SRUN_HINT = (
    ". If the PMI flavour is the problem, set EXA_DMRG_TEST_SRUN_MPI to one `srun --mpi=list` "
    "shows, or to empty for srun's default"
)


def launcher_probe_failure(argv, timeout=120):
    """Run the requested layout with `true`. Returns a reason string, or None if it works."""
    probe = shutil.which("true")
    if probe is None:  # every POSIX box has one; belt and braces
        probe = shutil.which("echo")
    if probe is None:
        return "no `true` on PATH to probe the launcher with"
    try:
        done = subprocess.run(  # noqa: S603 -- argv is the gate's own launcher, probe came from shutil.which
            [*argv, probe],
            timeout=timeout,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "the launcher did not finish a `true` probe within %d s" % (timeout,)
    except OSError as exc:
        return "the launcher could not be executed (%s)" % (exc,)
    if done.returncode != 0:
        tail = done.stdout.decode("utf-8", "replace").strip().splitlines()
        detail = tail[-1] if tail else "no output"
        return "the launcher exited %d on a `true` probe: %s" % (
            done.returncode,
            detail,
        )
    return None


def run(argv, timeout):
    """Launch, propagating the exit code. A timeout is a failure, see the module docstring."""
    print("[mpi_gate] %s" % " ".join(argv), flush=True)
    # start_new_session so the whole rank tree can be signalled: killing the launcher alone
    # leaves orphaned ranks holding the GPUs for every gate that follows.
    proc = subprocess.Popen(argv, start_new_session=True)  # noqa: S603 -- the gate's own launcher
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        print(
            "[mpi_gate] FAILED: no exit after %d s, killing the rank tree. A hang here is a "
            "deadlock, not slowness." % timeout,
            flush=True,
        )
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(os.getpgid(proc.pid), sig)
                proc.wait(timeout=20)
                break
            except (OSError, subprocess.TimeoutExpired):
                continue
        return 124  # the shell's convention for `timeout`, kept on purpose


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--np", type=int, required=True, help="total ranks")
    ap.add_argument(
        "--nodes", type=int, default=1, help="nodes to span; > 1 needs an allocation"
    )
    ap.add_argument(
        "--timeout", type=int, default=900, help="seconds before the gate fails"
    )
    ap.add_argument("--launcher", default="", help="mpiexec, as CMake found it")
    ap.add_argument(
        "--numproc-flag", default="-n", help="its rank-count flag, as CMake found it"
    )
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()

    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    if not cmd:
        print(
            "[mpi_gate] FAILED: nothing to launch (put the command after `--`)",
            flush=True,
        )
        return 2

    if args.nodes > 1:
        candidates = multinode_launches(args.np, args.nodes, args.launcher)
        if not candidates:
            return skip(
                "%d ranks over %d nodes: %s"
                % (args.np, args.nodes, multinode_skip_reason(args.nodes))
            )
        launch, reason = None, None
        for cand in candidates:
            reason = launcher_probe_failure(cand)
            if reason is None:
                launch = cand
                break
            if cand[0] == "srun":
                reason += SRUN_HINT
            print(
                "[mpi_gate] %s rejected the layout, trying the next spelling: %s"
                % (cand[0], reason),
                flush=True,
            )
    else:
        launcher = args.launcher or shutil.which("mpirun") or shutil.which("mpiexec")
        if not launcher:
            return skip("%d ranks: no MPI launcher found (mpirun/mpiexec)" % args.np)
        # --oversubscribe so a 2-rank gate runs on a 1-core CI box; --bind-to none keeps OpenMP
        # off a single core. Both are OpenMPI spellings, hence the fallback below.
        launch = [
            launcher,
            args.numproc_flag,
            str(args.np),
            "--bind-to",
            "none",
            "--oversubscribe",
        ]

        reason = launcher_probe_failure(launch)
        if reason is not None:
            # Retry bare before giving up: on MPICH (or any non-OpenMPI launcher) the two flags
            # above are what failed, not the launcher, and skipping would drop coverage on a
            # working box.
            bare = launch[:3]
            if launcher_probe_failure(bare) is None:
                print(
                    "[mpi_gate] launcher rejected --bind-to/--oversubscribe; running bare",
                    flush=True,
                )
                launch, reason = bare, None
    if launch is None or reason is not None:
        return skip("%d rank(s) over %d node(s): %s" % (args.np, args.nodes, reason))

    return run(launch + cmd, args.timeout)


if __name__ == "__main__":
    sys.exit(main())
