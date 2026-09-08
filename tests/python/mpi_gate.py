#!/usr/bin/env python
"""Launch a multi-rank gate, or SKIP with a reason the reader can act on.

    python mpi_gate.py --np 2 -- <cmd...>                    one node, via mpirun
    python mpi_gate.py --np 8 --nodes 2 -- <cmd...>          across nodes, via srun

Every multi-rank gate in tests/CMakeLists.txt goes through this. It exists for two reasons, and
the second is the one that was missing:

1. A BOX WITHOUT A WORKING LAUNCHER SHOULD SKIP, NOT FAIL. `mpirun` present is not `mpirun`
   working: inside a Slurm allocation OpenMPI selects its Slurm RAS/PLM components and then, from
   inside a container, cannot read the allocation — it dies in ras_base_allocate.c before any test
   code runs. Eight gates went red for that, which says nothing about the engine. They now skip.

2. MULTI-NODE COVERAGE HAS TO BE ABLE TO SAY WHY IT IS ABSENT. Every multi-rank gate in this
   suite ran on ONE node, because `mpirun -n 2` cannot span a boundary — which is why a cross-node
   deadlock (#25) and a cross-node wrong energy both went unnoticed by CI. A gate that self-skips
   with "not a multi-node allocation" is honest; one that silently never existed is not.

WHY MULTI-NODE NEEDS srun, AND WHY IT OFTEN SKIPS. On a Slurm site the layout comes from outside
the container: `srun` wraps `singularity exec`, never the other way round, and the image ships no
`srun` at all (measured: mpirun and mpiexec, no srun/sbatch/scontrol). So a ctest gate running
inside the image CANNOT create a cross-node layout and must say so. The launch that does work is
in tests/multinode/ — run it from the batch script, outside the container.

THE PROBE'S LIMIT, stated so it is not mistaken for more. It launches `true` under the launcher,
which catches everything that fails before user code — a missing or misconfigured launcher, the
RAS/PLM case above, a layout the allocation cannot satisfy. It does NOT call MPI_Init, so a
transport that only fails there (an unbound PMIx socket, say) reaches the gate as a failure rather
than a skip. That is the right side to err on: a launcher that starts processes but cannot wire
them is a real defect on a box that claims MPI.

A TIMEOUT IS A FAILURE, NEVER A SKIP. #25 deadlocks rather than crashing, and ctest's default
1500 s per test would let one hang the suite before reporting anything useful.
"""

import argparse
import os
import shutil
import signal
import subprocess
import sys

# Skips print this so ctest's SKIP_REGULAR_EXPRESSION picks them up (issue #13: a self-skipping
# gate must not be counted as a pass).
SKIP = 'SKIP:'


def skip(reason):
    print('%s %s' % (SKIP, reason), flush=True)
    return 0


def _int_env(*names):
    for name in names:
        try:
            return int(os.environ[name])
        except (KeyError, ValueError):
            continue
    return 0


def multinode_skip_reason(nodes):
    """Why a cross-node launch is impossible here, or None if it is possible.

    Deliberately checks the ALLOCATION rather than the machine. Whether a second node exists on
    the cluster is not the question; whether this job was given one is.
    """
    if not shutil.which('srun'):
        return ('no srun on PATH — a cross-node layout cannot be created from here (a container '
                'ships no Slurm client). Launch multi-node from outside: see tests/multinode/')
    if not os.environ.get('SLURM_JOB_ID'):
        return 'not inside a Slurm allocation, so there is no second node to reach'
    have = _int_env('SLURM_JOB_NUM_NODES', 'SLURM_NNODES')
    if have < nodes:
        return ('the allocation has %d node(s), this gate needs %d — submit with -N %d'
                % (have, nodes, nodes))
    # An srun-LAUNCHED step, which is not the same as a step id. Measured on Slurm 25.05: the
    # batch step sets SLURM_PROCID/LOCALID/NODEID/TASK_PID and no SLURM_STEP_* at all, while srun
    # adds SLURM_STEP_ID along with its own comm endpoint. The endpoint is the safer key — slurmd
    # launches the batch step, not srun, so it cannot appear there, whereas a site that does export
    # SLURM_STEP_ID in the batch step would make this skip from the very place the docstring
    # recommends running it, silently removing the only cross-node coverage there is.
    if os.environ.get('SLURM_STEP_LAUNCHER_PORT') or os.environ.get('SLURM_SRUN_COMM_HOST'):
        return ('already inside an srun step; nesting one would deadlock on the step allocation. '
                'Run ctest from the batch script itself, not under srun')
    return None


def launcher_probe_failure(argv, timeout=120):
    """Run the requested layout with `true`. Returns a reason string, or None if it works."""
    probe = shutil.which('true')
    if probe is None:                      # every POSIX box has one; belt and braces
        probe = shutil.which('echo')
    if probe is None:
        return 'no `true` on PATH to probe the launcher with'
    try:
        done = subprocess.run(argv + [probe], timeout=timeout,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except subprocess.TimeoutExpired:
        return 'the launcher did not finish a `true` probe within %d s' % (timeout,)
    except OSError as exc:
        return 'the launcher could not be executed (%s)' % (exc,)
    if done.returncode != 0:
        tail = done.stdout.decode('utf-8', 'replace').strip().splitlines()
        detail = tail[-1] if tail else 'no output'
        return 'the launcher exited %d on a `true` probe — %s' % (done.returncode, detail)
    return None


def run(argv, timeout):
    """Launch, propagating the exit code. A timeout is a FAILURE — see the module docstring."""
    print('[mpi_gate] %s' % ' '.join(argv), flush=True)
    # start_new_session so the whole rank tree can be signalled: killing the launcher alone
    # leaves orphaned ranks holding the GPUs for every gate that follows.
    proc = subprocess.Popen(argv, start_new_session=True)
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        print('[mpi_gate] FAILED: no exit after %d s — killing the rank tree. A hang here is a '
              'deadlock, not slowness; see issue #25.' % timeout, flush=True)
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(os.getpgid(proc.pid), sig)
                proc.wait(timeout=20)
                break
            except (OSError, subprocess.TimeoutExpired):
                continue
        return 124                        # the shell's convention for `timeout`, kept on purpose


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--np', type=int, required=True, help='total ranks')
    ap.add_argument('--nodes', type=int, default=1, help='nodes to span; > 1 requires srun')
    ap.add_argument('--timeout', type=int, default=900, help='seconds before the gate FAILS')
    ap.add_argument('--launcher', default='', help='mpiexec, as CMake found it')
    ap.add_argument('--numproc-flag', default='-n', help='its rank-count flag, as CMake found it')
    ap.add_argument('cmd', nargs=argparse.REMAINDER)
    args = ap.parse_args()

    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == '--' else args.cmd
    if not cmd:
        print('%s nothing to launch (put the command after `--`)' % SKIP)
        return 2

    if args.nodes > 1:
        reason = multinode_skip_reason(args.nodes)
        if reason is not None:
            return skip('%d ranks over %d nodes — %s' % (args.np, args.nodes, reason))
        per_node = -(-args.np // args.nodes)          # ceil, so an uneven split still fills
        launch = ['srun', '--nodes=%d' % args.nodes, '--ntasks=%d' % args.np,
                  '--ntasks-per-node=%d' % per_node, '--label']
        # Site-specific and overridable: Leonardo needs pmix_v3, other sites differ, and an empty
        # value asks srun for its own default rather than forcing one that may not be built in.
        pmi = os.environ.get('DMRG_TEST_SRUN_MPI', 'pmix_v3')
        if pmi:
            launch.append('--mpi=%s' % pmi)
    else:
        launcher = args.launcher or shutil.which('mpirun') or shutil.which('mpiexec')
        if not launcher:
            return skip('%d ranks — no MPI launcher found (mpirun/mpiexec)' % args.np)
        # --oversubscribe so a 2-rank gate runs on a 1-core CI box; --bind-to none keeps OpenMP
        # off a single core. Both are what the gates used before this shim existed, and both are
        # OpenMPI spellings — hence the fallback below rather than a hard assumption.
        launch = [launcher, args.numproc_flag, str(args.np), '--bind-to', 'none', '--oversubscribe']

    reason = launcher_probe_failure(launch)
    if reason is not None and args.nodes == 1:
        # Retry bare before giving up: on MPICH (or any launcher that is not OpenMPI) the two
        # flags above are what failed, not the launcher, and skipping there would quietly drop
        # coverage on a box whose MPI works perfectly well.
        bare = launch[:3]
        if launcher_probe_failure(bare) is None:
            print('[mpi_gate] launcher rejected --bind-to/--oversubscribe; running bare',
                  flush=True)
            launch, reason = bare, None
    if reason is not None:
        return skip('%d rank(s) over %d node(s) — %s' % (args.np, args.nodes, reason))

    return run(launch + cmd, args.timeout)


if __name__ == '__main__':
    sys.exit(main())
