#!/bin/bash
# The multi-rank gates, ACROSS a node boundary.
#
#   tests/multinode/run.sh --nodes 2 --tasks-per-node 4
#   tests/multinode/run.sh --nodes 2 --tasks-per-node 4 --exec 'singularity exec --nv img.sif'
#
# WHY THIS IS A SCRIPT AND NOT A ctest GATE. The layout has to be created from OUTSIDE the
# container: `srun` wraps `singularity exec`, never the reverse, and an image ships no Slurm
# client — so a gate running inside the image cannot make a cross-node layout at all. The two
# *_multinode gates in tests/CMakeLists.txt are the same drivers, and they skip with that reason
# whenever it applies. This is how they get run where the suite itself is containerized.
#
# Run it from a batch script, NOT under srun: nesting a step inside a step deadlocks on the
# allocation. See leonardo.sbatch next to this file.

set -uo pipefail

NODES=2
TPN=4
EXEC=""
OUT="${PWD}/multinode-${SLURM_JOB_ID:-local}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PMI="${DMRG_TEST_SRUN_MPI:-pmix_v3}"

while [[ $# -gt 0 ]]; do
    case $1 in
        --nodes)          NODES=$2; shift 2 ;;
        --tasks-per-node) TPN=$2;   shift 2 ;;
        --exec)           EXEC=$2;  shift 2 ;;
        --out)            OUT=$2;   shift 2 ;;
        --repo)           REPO=$2;  shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

NP=$(( NODES * TPN ))
TESTS="$REPO/tests/python"

command -v srun >/dev/null || { echo "SKIP: no srun — this needs a Slurm allocation"; exit 0; }
[[ ${SLURM_JOB_ID:-} ]]    || { echo "SKIP: not inside a Slurm allocation"; exit 0; }
HAVE=${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-0}}
(( HAVE >= NODES ))        || { echo "SKIP: allocation has $HAVE node(s), need $NODES"; exit 0; }

mkdir -p "$OUT"
echo "multinode: $NP ranks over $NODES nodes  ·  repo $REPO  ·  logs $OUT"
PASS=(); FAIL=(); SKIP=()

# rung <label> <cap_s> <env-assignments...> -- <driver-path>
rung() {
    local label=$1 cap=$2; shift 2
    local envs=()
    while [[ $# -gt 0 && $1 != "--" ]]; do envs+=("$1"); shift; done
    shift                                        # past the --
    local log="$OUT/${label}.log"
    echo
    echo "############ $label — np=$NP over $NODES nodes ############"
    if [[ ${#envs[@]} -gt 0 ]]; then echo "  env: ${envs[*]}"; fi
    # `timeout` outside srun as well as srun --time inside it: a single SIGINT does not stop
    # srun, and a DEADLOCK has to end as a failure rather than eat the allocation. rc 124/143
    # means the cap was hit — a hang, NOT a wrong answer.
    timeout -k 20 $(( cap + 60 )) \
      srun --label --mpi="$PMI" --time="$(printf '00:%02d:%02d' $((cap/60)) $((cap%60)))" \
           --nodes="$NODES" --ntasks="$NP" --ntasks-per-node="$TPN" \
           ${EXEC:+$EXEC} env ${envs[@]+"${envs[@]}"} python -u "$@" > "$log" 2>&1
    local rc=$?
    if   grep -q "SKIP:" "$log";        then SKIP+=("$label"); echo "--> SKIPPED"
    elif [[ $rc -eq 124 || $rc -eq 143 ]]; then FAIL+=("$label HUNG"); echo "--> HUNG (cap ${cap}s)"
    elif [[ $rc -eq 0 ]];               then PASS+=("$label"); echo "--> PASS"
    else FAIL+=("$label rc=$rc");            echo "--> FAIL rc=$rc"; fi
    grep -hE "^0: *(ok|FAIL)|RESULT |SKIP:|DISTRIBUTES|max per-rank|cell:|raised" "$log" \
      | sed 's/^[0-9]*: *//' | head -30
}

# ---------------------------------------------------------------------------------- correctness
# The scaled cell (mpi2_driver.cell_for: CAS(10,10) M=1024 above np=4). Everything the single-node
# gate proves, on a layout that crosses the fabric — and the integral broadcast in particular now
# has a real Bcast to make rather than a shared-memory copy.
rung mpi2 900 -- "$TESTS/mpi2_driver.py"

# The working set must still distribute when the ranks are not on one box. Bound is np-generic.
rung distrib 900 -- "$TESTS/twogpu_2rank.py"

# ---------------------------------------------------------------------------- the #25 reproducer
# EXPECTED RED, and here rather than in ctest for that reason. CAS(8,8) at np=8 deadlocks across
# nodes in the DEFAULT P/Q mode: measured stopping at the first sweep turnaround, every rank on
# the same edge bond (ML=256 MR=1), none diverging at bond level. The pair is the point — the same
# cell with pq_stored=1 completes in seconds, which is what makes the first rung a deadlock rather
# than a slow cell. Remove both when #25 closes and the first one goes green.
# ASYMMETRIC CAPS, on purpose. 420 s is far more than the ~3 s this cell's solve takes, so it is
# ample to call the default mode hung. Mode A has to be given much longer, because it does not
# hang: it runs the whole file including a CAS(8,8) CASSCF, which is ~100 solves through
# approx_kernel. Measured at a 420 s cap it was still progressing normally in section [6] — a cap
# kill there would have been read as a second deadlock, which is exactly the wrong conclusion.
rung deadlock_25       420 DMRG_TEST_CELL=8,8,256                          -- "$TESTS/mpi2_driver.py"
rung deadlock_25_modeA 1500 DMRG_TEST_CELL=8,8,256 DMRG_QOPS_PQ_STORED=1   -- "$TESTS/mpi2_driver.py"

echo
echo "############ summary ############"
printf "  PASS    %s\n" "${PASS[*]:-none}"
printf "  FAIL    %s\n" "${FAIL[*]:-none}"
printf "  SKIP    %s\n" "${SKIP[*]:-none}"
echo "  (deadlock_25 is expected in FAIL until #25 closes; deadlock_25_modeA is expected to PASS)"
echo "  logs: $OUT"

# Only the rungs that are supposed to be green decide the exit code: deadlock_25 failing is the
# documented state of #25, not a result of this run.
for f in ${FAIL[@]+"${FAIL[@]}"}; do
    [[ $f == "deadlock_25 "* ]] || exit 1
done
exit 0
