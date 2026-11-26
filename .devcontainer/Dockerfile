# gpu-dmrg development image.
# CUDA devel base so the GPU toolchain is ready for later milestones (M3+),
# even though M1/M2 are CPU-only. See SPEC.md.
FROM nvidia/cuda:12.6.2-devel-ubuntu24.04

ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    g++ \
    cmake \
    ninja-build \
    git \
    ca-certificates \
    wget \
    python3 \
    python3-dev \
    python3-venv \
    python3-pip \
    libopenmpi-dev \
    openmpi-bin \
    libopenblas-dev \
    xz-utils \
 && rm -rf /var/lib/apt/lists/*

# Node.js for the documentation site (docs/, Fumadocs on Next.js), from the official archive
# with its checksum.
ARG NODE_VERSION=22.23.5
RUN case "$(dpkg --print-architecture)" in amd64) arch=x64 ;; arm64) arch=arm64 ;; esac \
 && tarball="node-v${NODE_VERSION}-linux-${arch}.tar.xz" \
 && wget -q "https://nodejs.org/dist/v${NODE_VERSION}/${tarball}" \
 && wget -q -O - "https://nodejs.org/dist/v${NODE_VERSION}/SHASUMS256.txt" | grep " ${tarball}\$" | sha256sum -c - \
 && tar -xJf "${tarball}" -C /usr/local --strip-components=1 \
        --exclude=CHANGELOG.md --exclude=LICENSE --exclude=README.md \
 && rm "${tarball}"

# Python virtual environment.
# Ubuntu 24.04 marks the system Python as externally managed (PEP 668), so we
# install everything into an isolated venv instead of the system interpreter.
ENV VENV=/opt/venv
RUN python3 -m venv "$VENV"
ENV PATH="$VENV/bin:$PATH"

# Reference/oracle stack (Block2 + PySCF) and the build/test tooling.
RUN pip install --no-cache-dir --upgrade pip wheel \
 && pip install --no-cache-dir \
        numpy \
        scipy \
        pyscf \
        block2 \
        nanobind \
        mpi4py \
        pytest

# BLAS/LAPACK for our engines is OpenBLAS (libopenblas-dev, apt'd above): portable LP64,
# standard dgemm_/dsyev_/dgesdd_/cblas_dgemm symbols. CMake links it; we pin it to a single
# thread and parallelize with OpenMP ourselves (see cpp/src/compop/core/matrix.cpp). MKL still ships as
# a block2 pip dependency (used by the Block2 reference only); MKL_THREADING_LAYER=GNU keeps
# its threaded LAPACK working there (its default Intel OpenMP runtime is absent here).
ENV MKL_THREADING_LAYER=GNU

# Enforce the project's local resource limits by default (see CLAUDE.md):
# compile with at most 2 threads, cap runtime/test threading at 4.
ENV CMAKE_BUILD_PARALLEL_LEVEL=2
ENV OMP_NUM_THREADS=4

WORKDIR /workspaces/gpu-dmrg
