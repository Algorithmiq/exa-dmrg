#!/bin/bash
# The multi-rank gates, across a node boundary.
#
#   tests/multinode/run.sh --nodes 2 --tasks-per-node 4
#   tests/multinode/run.sh --nodes 2 --tasks-per-node 4 --exec 'singularity exec --nv img.sif'
#
#   tests/multinode/run.sh --nodes 2 --tasks-per-node 4 --hostfile ~/hosts.txt
#
# A script and not a ctest gate because the layout has to be created from outside the container:
# the launcher wraps `singularity exec`, never the reverse, and an image ships no batch-system
# client. The two *_multinode gates in tests/CMakeLists.txt are the same drivers and skip with
# that reason.
#
# The ranks are placed by srun where the resource manager provides it, otherwise by mpirun with a
# hostfile, so this is not tied to Slurm. Run it from a batch script, and not under srun: nesting
# a step inside a step deadlocks on the allocation. See slurm.sbatch next to this file.

set -uo pipefail

NODES=2
TPN=4
EXEC=""
OUT="${PWD}/multinode-${SLURM_JOB_ID:-${PBS_JOBID:-${LSB_JOBID:-local}}}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PMI="${DMRG_TEST_SRUN_MPI:-pmix_v3}"
HOSTFILE="${DMRG_TEST_HOSTFILE:-}"

while [[ $# -gt 0 ]]; do
    case $1 in
        --nodes)          NODES=$2; shift 2 ;;
        --tasks-per-node) TPN=$2;   shift 2 ;;
        --exec)           EXEC=$2;  shift 2 ;;
        --out)            OUT=$2;   shift 2 ;;
        --repo)           REPO=$2;  shift 2 ;;
        --hostfile)       HOSTFILE=$2; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

NP=$(( NODES * TPN ))
TESTS="$REPO/tests/python"

# Which launcher can make a cross-node layout here. Not tied to one batch system: srun where the
# resource manager provides it, otherwise mpirun with a hostfile, which is what PBS, LSF and a
# bare cluster give. DMRG_TEST_MULTINODE=srun|hostfile forces one.
: "${DMRG_TEST_MULTINODE:=}"
[[ $HOSTFILE ]] || for v in "${PBS_NODEFILE:-}" "${LSB_DJOB_HOSTFILE:-}" "${HOSTFILE:-}"; do
    [[ -r ${v:-} ]] && { HOSTFILE=$v; break; }
done
HOSTS=0
[[ -r ${HOSTFILE:-} ]] && HOSTS=$(awk '{print $1}' "$HOSTFILE" | sort -u | grep -c .)

LAUNCH=()
if [[ ${DMRG_TEST_MULTINODE} != hostfile ]] && command -v srun >/dev/null \
   && (( ${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-0}} >= NODES )); then
    LAUNCH=(srun --label --nodes="$NODES" --ntasks="$NP" --ntasks-per-node="$TPN")
    [[ $PMI ]] && LAUNCH+=(--mpi="$PMI")
elif [[ ${DMRG_TEST_MULTINODE} != srun ]] && (( HOSTS >= NODES )) \
     && command -v mpirun >/dev/null; then
    LAUNCH=(mpirun -np "$NP" --hostfile "$HOSTFILE" --map-by "ppr:$TPN:node" --bind-to none)
else
    echo "SKIP: no way to place $NP ranks on $NODES nodes from here. Needs either an allocation"
    echo "      srun can use, or a hostfile naming >= $NODES hosts (DMRG_TEST_HOSTFILE,"
    echo "      PBS_NODEFILE, LSB_DJOB_HOSTFILE) and mpirun on PATH."
    exit 0
fi

mkdir -p "$OUT"
echo "multinode: $NP ranks over $NODES nodes  ·  ${LAUNCH[0]}  ·  repo $REPO  ·  logs $OUT"
PASS=(); FAIL=(); SKIP=()

# rung <label> <cap_s> <env-assignments...> -- <driver-path>
rung() {
    local label=$1 cap=$2; shift 2
    local envs=()
    while [[ $# -gt 0 && $1 != "--" ]]; do envs+=("$1"); shift; done
    shift                                        # past the --
    local log="$OUT/${label}.log"
    echo
    echo "############ $label: np=$NP over $NODES nodes ############"
    if [[ ${#envs[@]} -gt 0 ]]; then echo "  env: ${envs[*]}"; fi
    # `timeout` around the launcher, plus srun's own --time where the launcher is srun: a single
    # SIGINT does not stop srun, and a deadlock has to end as a failure rather than eat the
    # allocation. rc 124/143 means the cap was hit, which is a hang and not a wrong answer.
    local cap_arg=()
    [[ ${LAUNCH[0]} == srun ]] \
      && cap_arg=(--time="$(printf '00:%02d:%02d' $((cap/60)) $((cap%60)))")
    timeout -k 20 $(( cap + 60 )) \
      "${LAUNCH[@]}" ${cap_arg[@]+"${cap_arg[@]}"} \
           ${EXEC:+$EXEC} env ${envs[@]+"${envs[@]}"} python -u "$@" > "$log" 2>&1
    local rc=$?
    if   grep -q "SKIP:" "$log";        then SKIP+=("$label"); echo "--> SKIPPED"
    elif [[ $rc -eq 124 || $rc -eq 143 ]]; then FAIL+=("$label HUNG"); echo "--> HUNG (cap ${cap}s)"
    elif [[ $rc -eq 0 ]];               then PASS+=("$label"); echo "--> PASS"
    else FAIL+=("$label rc=$rc");            echo "--> FAIL rc=$rc"; fi
    grep -hE "^0: *(ok|FAIL)|RESULT |SKIP:|distributes|max per-rank|cell:|raised" "$log" \
      | sed 's/^[0-9]*: *//' | head -30
}

# ---------------------------------------------------------------------------------- correctness
# Both cells, named here as the ctest gates name them. Everything the single-node gate proves,
# on a layout where the integral broadcast crosses the fabric. The small one skips: CAS(4,4)
# hangs at 6 ranks and above in the default P/Q mode (#25).
rung mpi2       900 DMRG_TEST_CELL=10,10,512 -- "$TESTS/mpi2_driver.py"
rung mpi2_small 900 DMRG_TEST_CELL=4,4,200   -- "$TESTS/mpi2_driver.py"

# The working set must still distribute when the ranks are not on one box. Bound is np-generic.
rung distrib 900 -- "$TESTS/twogpu_2rank.py"

# ---------------------------------------------------------------------------- the #25 reproducer
# Expected red, and here rather than in ctest for that reason. CAS(8,8) at np=8 deadlocks across
# nodes in the default P/Q mode, at the first sweep turnaround, every rank on the same edge bond
# (ML=256 MR=1). The pair is the point: the same cell with pq_stored=1 completes in seconds, which
# is what makes the first rung a deadlock rather than a slow cell. Remove both when #25 closes.
#
# The caps are asymmetric on purpose. 420 s is far more than this cell's solve needs, so it is
# ample to call the default mode hung. Mode A does not hang and runs the whole file including a
# CAS(8,8) CASSCF, which is ~100 solves through approx_kernel: at a 420 s cap it was still
# progressing in section [6], and a cap kill there reads as a second deadlock.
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
