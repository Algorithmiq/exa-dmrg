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

"""HPCCM recipe for gpu-dmrg's base image: CUDA, InfiniBand, UCX, PMIx and Open MPI.

Render it with
``uvx hpccm==26.5.0 --recipe tools/container/base.py --format docker --userarg arch=x86_64``
(or ``arch=aarch64``). container.yml tags the image with a hash of that output, so changing
anything here (or the hpccm version) produces a new base image.

The image serves Leonardo (A100), MareNostrum5 (H100), both x86_64, and JUPITER (GH200,
aarch64). Ranks are launched by Slurm with ``srun --mpi=pmix`` and talk over InfiniBand
through UCX, which is built with CUDA and GDRCopy so that device buffers go straight to the
network. The communication stack is compiled in a CUDA devel image; the image itself is the
CUDA base image with the stack's runtime files, Python and a virtual environment for the
package (tools/container/Dockerfile).
"""

# hpccm runs this file with ``Stage0``, ``Stage1`` and ``USERARG`` predefined.
# ruff: noqa: INP001, F821

from __future__ import annotations

import copy

from hpccm.building_blocks import gdrcopy, gnu, openmpi, packages, pmix, python, ucx
from hpccm.primitives import baseimage, comment, environment, label, shell

ARCH = USERARG.get("arch", "x86_64")
# the CUDA of the gpu-dmrg-cu12 wheel; the runtime libraries themselves come with the wheel
CUDA_VERSION = "12.9.1"
UBUNTU = "ubuntu24.04"
DOCA_OFED_VERSION = "3.5.0"
GDRCOPY_VERSION = "2.5.1"
UCX_VERSION = "1.22.0"
PMIX_VERSION = "5.0.11"
OPENMPI_VERSION = "5.0.11"

UCX_PREFIX = "/usr/local/ucx"
PMIX_PREFIX = "/usr/local/pmix"

if ARCH not in ("x86_64", "aarch64"):
    msg = f"arch is {ARCH!r}: x86_64 or aarch64"
    raise ValueError(msg)

# DOCA-OFED's InfiniBand user space, from its own signed repository: the libraries UCX builds
# against and loads at run time. Without a host InfiniBand device UCX falls back to TCP.
DOCA_REPOSITORY = (
    f"https://linux.mellanox.com/public/repo/doca/{DOCA_OFED_VERSION}/{UBUNTU}/"
    + ("x86_64" if ARCH == "x86_64" else "arm64-sbsa")
)
DOCA_KEYRING = "/usr/share/keyrings/doca_keyring.gpg"
DOCA_PACKAGES = (
    "ibverbs-providers ibverbs-utils libibmad-dev libibmad5 libibumad-dev libibumad3"
    " libibverbs-dev libibverbs1 librdmacm-dev librdmacm1"
)


# hpccm runs the recipe with separate globals and locals: a function here wouldn't see the names
# above, so the steps are a list
DOCA_OFED = [
    comment(f"DOCA OFED version {DOCA_OFED_VERSION}"),
    packages(ospackages=["ca-certificates", "wget"]),
    shell(
        commands=[
            f"wget -qO {DOCA_KEYRING} {DOCA_REPOSITORY}/doca_keyring.gpg",
            (
                f'echo "deb [signed-by={DOCA_KEYRING}] {DOCA_REPOSITORY}/ ./"'
                " > /etc/apt/sources.list.d/doca.list"
            ),
            "apt-get update -y",
            (
                "DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends"
                f" {DOCA_PACKAGES}"
            ),
            "rm -rf /var/lib/apt/lists/*",
        ]
    ),
]


# The build stage: compilers, the CUDA toolkit and the communication stack from source
Stage0 += baseimage(
    image=f"nvcr.io/nvidia/cuda:{CUDA_VERSION}-devel-{UBUNTU}",
    _arch=ARCH,
    _distro="ubuntu24",
    _as="build",
)
compiler = gnu(fortran=False)
Stage0 += compiler
# what PMIx and Open MPI build against
Stage0 += packages(
    ospackages=[
        "libevent-dev",
        "libhwloc-dev",
        "libnuma-dev",
        "pkg-config",
        "zlib1g-dev",
    ]
)
for step in DOCA_OFED:
    Stage0 += step
Stage0 += gdrcopy(version=GDRCOPY_VERSION, toolchain=compiler.toolchain)
Stage0 += ucx(
    version=UCX_VERSION,
    prefix=UCX_PREFIX,
    cuda=True,
    gdrcopy=True,
    ofed=True,
    enable_mt=True,
    knem=False,
    xpmem=False,
    toolchain=compiler.toolchain,
)
Stage0 += pmix(version=PMIX_VERSION, prefix=PMIX_PREFIX, toolchain=compiler.toolchain)
# CUDA by its paths: the devel image has libcuda only as a stub, and a bare --with-cuda leaves
# Open MPI without its CUDA accelerator component. hpccm takes the path from the toolchain.
openmpi_toolchain = copy.copy(compiler.toolchain)
openmpi_toolchain.CUDA_HOME = "/usr/local/cuda"
Stage0 += openmpi(
    version=OPENMPI_VERSION,
    pmix=PMIX_PREFIX,
    ucx=UCX_PREFIX,
    cuda=True,
    with_slurm=True,
    configure_opts=[
        "--disable-getpwuid",
        "--enable-orterun-prefix-by-default",
        "--with-cuda-libdir=/usr/local/cuda/lib64/stubs",
    ],
    toolchain=openmpi_toolchain,
)

# The image: CUDA's base image (no toolkit), the stack's runtime files, Python
Stage1 += baseimage(
    image=f"nvcr.io/nvidia/cuda:{CUDA_VERSION}-base-{UBUNTU}",
    _arch=ARCH,
    _distro="ubuntu24",
)
Stage1 += label(
    metadata={
        "org.opencontainers.image.source": "https://github.com/Algorithmiq/gpu-dmrg",
        "org.opencontainers.image.description": '"Base image (CUDA, UCX, PMIx, Open MPI) of gpu-dmrg"',
        "org.opencontainers.image.licenses": "Apache-2.0",
    }
)
for step in DOCA_OFED:
    Stage1 += step
Stage1 += Stage0.runtime()
Stage1 += python(python2=False, devel=False)
# the runtime libraries of PMIx and Open MPI (Ubuntu 24.04's names)
Stage1 += packages(
    ospackages=[
        "libevent-core-2.1-7t64",
        "libevent-pthreads-2.1-7t64",
        "libgomp1",
        "libhwloc15",
        "libnuma1",
        "zlib1g",
        "python3-venv",
    ]
)
Stage1 += environment(
    variables={
        # Slurm may offer munge authentication to the PMIx client, which is built without it;
        # the client then warns before falling back to native. Ask for native directly.
        "PMIX_MCA_psec": "native",
        # The image's PMIx 5 talks to the PMIx of the host's Slurm (3.1.5 on Leonardo), whose
        # shared-memory data stores (gds) often don't match; the client keeps its own (hash).
        "PMIX_MCA_gds": "hash",
    }
)
