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

"""The exceptions of gpu_dmrg."""

from __future__ import annotations


class MPIUnavailableError(ImportError):
    """mpi4py finds no MPI library, which the engine needs even on one rank."""


class MPIAbiMismatchError(ImportError):
    """mpi4py loads an MPI library whose ABI family this wheel has no extension for."""


class MixedInstallError(ImportError):
    """The package holds the files of more than one of gpu-dmrg, gpu-dmrg-cu12 and gpu-dmrg-cu13."""
