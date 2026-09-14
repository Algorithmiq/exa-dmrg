#!/bin/bash
#SBATCH -N 2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:4
#SBATCH -t 01:00:00
#SBATCH -J dmrg_multinode
#SBATCH -o dmrg_multinode_%j.out

# A worked example of run.sh on a Slurm site with four GPUs per node and the suite in a
# container. The account, partition and image are site-specific; the shape is what transfers.
#
#     sbatch -A <account> -p <partition> tests/multinode/slurm.sbatch
#
# Give it an hour: the four rungs include a 420 s deadlock cap, so a short-queue QoS will not
# fit. Do not run it under srun, since run.sh opens its own steps and nesting deadlocks on the
# allocation.

set -uo pipefail

REPO=${REPO:?set REPO to the gpu-dmrg checkout}
SIF=${SIF:?set SIF to the container image}
BUILD=${BUILD:-$REPO/build}

# The image declares PYTHONPATH itself and, for names it declares, the image wins over a plain
# export, so the extension under test must be handed over with the SINGULARITYENV_ prefix or the
# run silently tests the one baked into the image.
export SINGULARITYENV_PYTHONPATH=$BUILD

# Binding /var/spool/slurmd is required: Slurm's PMIx plugin puts the step's server socket under
# it and exports the path as PMIX_SERVER_TMPDIR. Unbound, every rank hangs in PMIx_Init with no
# error naming the cause. TMPDIR because the image's root filesystem is read-only and OpenMPI's
# first act is to create a session directory.
export SINGULARITY_BIND=${SINGULARITY_BIND:-/var/spool/slurmd}
export TMPDIR=/tmp
export SINGULARITYENV_OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

# Silence OpenMPI's shared-memory CMA fallback. `ptrace_scope=2` plus a container with no
# capabilities makes process_vm_readv return EPERM, and OpenMPI narrates every occurrence:
#     [host:12345] Read -1, expected 16384, errno = 1
# Benign, since it appears on passing rungs too and OpenMPI falls back to a copy, but a CAS(8,8)
# CASSCF produced 40k of these lines in one log. Off skips the attempt rather than reporting it.
export OMPI_MCA_btl_vader_single_copy_mechanism=none
export OMPI_MCA_btl_sm_single_copy_mechanism=none      # the OpenMPI 5 spelling
export DMRG_QOPS_SCRATCH=${SCRATCH:?}/dmrg_scratch/$SLURM_JOB_ID
mkdir -p "$DMRG_QOPS_SCRATCH"

"$REPO/tests/multinode/run.sh" \
    --repo "$REPO" \
    --nodes "${SLURM_JOB_NUM_NODES}" \
    --tasks-per-node "${SLURM_NTASKS_PER_NODE:-4}" \
    --exec "singularity exec --nv $SIF" \
    --out "$SLURM_SUBMIT_DIR/multinode-$SLURM_JOB_ID"
rc=$?

rm -rf "$DMRG_QOPS_SCRATCH"
exit $rc
