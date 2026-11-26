"""Post-run diagnostics for a DMRG-CASSCF/CASCI object. PySCF never calls any of this.

    from gpu_dmrg.analysis import analyze_convergence, rdm_energy_residual

``convergence``  did the run converge, or did it stop somewhere
``residual``     do the measured RDMs reproduce the energy
"""

from __future__ import annotations

from .convergence import analyze_convergence
from .residual import rdm_energy_residual

__all__ = ["analyze_convergence", "rdm_energy_residual"]
