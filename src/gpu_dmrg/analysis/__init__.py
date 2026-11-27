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

"""Post-run diagnostics for a DMRG-CASSCF/CASCI object. PySCF never calls any of this.

    from gpu_dmrg.analysis import analyze_convergence, rdm_energy_residual

``convergence``  did the run converge, or did it stop somewhere
``residual``     do the measured RDMs reproduce the energy
"""

from __future__ import annotations

from .convergence import analyze_convergence
from .residual import rdm_energy_residual

__all__ = ["analyze_convergence", "rdm_energy_residual"]
