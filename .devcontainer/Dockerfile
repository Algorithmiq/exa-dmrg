FROM ghcr.io/astral-sh/uv:0.13 AS uv

# Ubuntu 24.04, not the template's 26.04: NVIDIA's CUDA repository has no 26.04 build yet
FROM mcr.microsoft.com/devcontainers/base:ubuntu24.04

ARG DEBIAN_FRONTEND=noninteractive

COPY --from=uv --chown=vscode: /uv /uvx /bin/

# C++: the compiler, CMake and Ninja for the presets, Catch2 for the tests, gdb and clang-tidy,
# and clang++ with its sanitizer runtimes for the preset cpp-tsan
# just, for the justfile
# the engine's libraries: MPI, OpenBLAS (OpenMP comes with GCC)
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       build-essential \
       cmake \
       gdb \
       ninja-build \
       libcatch2-dev \
       clang-tidy \
       clang \
       libclang-rt-dev \
       just \
       libopenmpi-dev \
       openmpi-bin \
       libopenblas-dev \
       wget \
       xz-utils \
    && rm -rf /var/lib/apt/lists/*

# The CUDA toolkit for the GPU backend, from NVIDIA's repository. The container sees the GPUs
# of a host that has the NVIDIA Container Toolkit (devcontainer.json); elsewhere the engine
# runs its CPU path.
ARG CUDA_VERSION=12-6
RUN case "$(dpkg --print-architecture)" in amd64) repo=x86_64 ;; arm64) repo=sbsa ;; esac \
    && wget -q "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/${repo}/cuda-keyring_1.1-1_all.deb" \
    && dpkg -i cuda-keyring_1.1-1_all.deb \
    && rm cuda-keyring_1.1-1_all.deb \
    && apt-get update \
    && apt-get install -y --no-install-recommends "cuda-toolkit-${CUDA_VERSION}" libnccl-dev \
    && rm -rf /var/lib/apt/lists/*
ENV PATH="/usr/local/cuda/bin:${PATH}"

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

# MKL ships with block2 (the reference of some tests); its default Intel OpenMP runtime is
# absent here
ENV MKL_THREADING_LAYER=GNU
