# syntax=docker/dockerfile:1

# gpu-dmrg on top of the base image rendered from tools/container/base.py: the gpu-dmrg-cu12
# wheel of the image's platform, with the runtime dependencies that uv.lock pins. The build
# context holds only the wheel and requirements.txt, exported from uv.lock with the cu12
# group; container.yml passes BASE_IMAGE (content-addressed), WHEEL and NCCL.

ARG BASE_IMAGE
FROM ${BASE_IMAGE}

ARG WHEEL
# An NCCL for the oldest driver of the clusters, empty for the locked one. Leonardo's R535
# driver (CUDA 12.2) runs the CUDA 12.9 runtime, but not a recent NCCL, which calls driver
# functions it lacks. The amd64 image takes PyPI's 2.19.3, whose library is built for CUDA
# 12.3 (2.19.3+cuda12.3), not 12.2: it has yet to run on Leonardo. The engine needs NCCL 2.18
# or newer (ncclCommSplit).
ARG NCCL=""

ENV VIRTUAL_ENV=/opt/gpu-dmrg
ENV PATH=${VIRTUAL_ENV}/bin:${PATH}

# The runtime dependencies are exactly the locked set, from hash-checked wheels; the package
# then installs without dependencies, so one missing from the lock fails pip check instead of
# floating to the newest release. mpi4py's wheel loads the image's Open MPI.
RUN --mount=type=bind,source=${WHEEL},target=/tmp/${WHEEL} \
    --mount=type=bind,source=requirements.txt,target=/tmp/requirements.txt \
    python3 -m venv "${VIRTUAL_ENV}" && \
    pip install --no-cache-dir --only-binary=:all: --require-hashes \
        --requirement /tmp/requirements.txt && \
    pip install --no-cache-dir --no-deps "/tmp/${WHEEL}" && \
    if [ -n "${NCCL}" ]; then \
        pip install --no-cache-dir --only-binary=:all: --no-deps "nvidia-nccl-cu12==${NCCL}"; \
    fi && \
    pip check
