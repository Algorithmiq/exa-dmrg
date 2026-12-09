"""
exa-dmrg compop engine: complementary-operator DMRG — two-site,
SZ sector, block-sparse throughout, device-resident matvec/renormalization on gpu=True
"""

from collections.abc import Sequence
from typing import Annotated, overload

import mpi4py.MPI
import numpy as np
from numpy.typing import NDArray

def version() -> str:
    """Return the library version string."""

def config_fields() -> list:
    """
    The engine configuration fields: tuning key, environment variable, type and default.
    """

class Dmrg:
    """
    DMRG session: compute(max_bond, n_sweeps[, warmup_bond, e_conv]) retains the converged MPS; measure_s2()/orbital_entropy() run on demand; cleanup() drops the MPS (also on destruction). Above one rank the constructor is collective and takes rank 0's integrals on every rank. comm: an mpi4py communicator, None for MPI_COMM_WORLD. The engine runs on a duplicate of it, which it frees when the communicator is freed: the session's calls raise after that. gpu_device: a device index, -1 for the runtime default, or "auto" for one card per rank on each node (local_gpu_device), checked at the start of a run. reorder: the chain order — "off" (the integrals' own), "fiedler" (Fiedler order of the exchange integrals), "fiedler-mi" (Fiedler order of the mutual information of a probe solve at reorder_probe_bond, default max(16, max_bond // 8) and at most max_bond, for reorder_probe_sweeps (8) sweeps to reorder_probe_e_conv (1e-5)), or an explicit permutation (site k holds orbital order[k]). The integrals are permuted inside; every orbital-indexed result comes back in the caller's order. nroots: the roots of the target sector to solve for in energy order (1, the ground state; up to 10 run state-averaged over one chain of isometries), weights: theirs in the state-averaged density matrix (equal by default, normalized by the engine). distribution: "1d" (one map over the ranks) or "2d" (the ranks as a grid of rows x dist2d_cols columns, a row on one host; dist2d_cols 0 = the ranks per host).
    """

    @overload
    def __init__(
        self,
        h1e: Annotated[
            NDArray[np.float64],
            {"shape": (None, None), "order": "C", "writable": False},
        ],
        g2e: Annotated[
            NDArray[np.float64],
            {"shape": (None, None, None, None), "order": "C", "writable": False},
        ],
        ecore: float,
        n_elec: int,
        two_sz: int = 0,
        sym: str | None = None,
        gpu: bool | None = None,
        ooc: bool | None = None,
        profiling: int | None = None,
        gpu_chunk_doubles: int | None = None,
        plan_batch: int | None = None,
        n_threads: int | None = None,
        gpu_device: int | str | None = None,
        scratch_dir: str | None = None,
        tuning: dict | None = None,
        comm: mpi4py.MPI.Comm | None = None,
        reorder: str | Sequence[int] | None = None,
        reorder_probe_bond: int | None = None,
        reorder_probe_sweeps: int | None = None,
        reorder_probe_e_conv: float | None = None,
        nroots: int | None = None,
        weights: Sequence[float] | None = None,
        distribution: str | None = None,
        dist2d_cols: int | None = None,
    ) -> None: ...
    @overload
    def __init__(
        self,
        h1e_a: Annotated[
            NDArray[np.float64],
            {"shape": (None, None), "order": "C", "writable": False},
        ],
        h1e_b: Annotated[
            NDArray[np.float64],
            {"shape": (None, None), "order": "C", "writable": False},
        ],
        g2e_aa: Annotated[
            NDArray[np.float64],
            {"shape": (None, None, None, None), "order": "C", "writable": False},
        ],
        g2e_ab: Annotated[
            NDArray[np.float64],
            {"shape": (None, None, None, None), "order": "C", "writable": False},
        ],
        g2e_bb: Annotated[
            NDArray[np.float64],
            {"shape": (None, None, None, None), "order": "C", "writable": False},
        ],
        ecore: float,
        n_elec: int,
        two_sz: int = 0,
        sym: str | None = None,
        gpu: bool | None = None,
        ooc: bool | None = None,
        profiling: int | None = None,
        gpu_chunk_doubles: int | None = None,
        plan_batch: int | None = None,
        n_threads: int | None = None,
        gpu_device: int | str | None = None,
        scratch_dir: str | None = None,
        tuning: dict | None = None,
        comm: mpi4py.MPI.Comm | None = None,
        reorder: str | Sequence[int] | None = None,
        reorder_probe_bond: int | None = None,
        reorder_probe_sweeps: int | None = None,
        reorder_probe_e_conv: float | None = None,
        nroots: int | None = None,
        weights: Sequence[float] | None = None,
        distribution: str | None = None,
        dist2d_cols: int | None = None,
    ) -> None: ...
    def order(self) -> list[int] | None:
        """
        The chain order: site k holds orbital order()[k]. None when reorder is off. Raises while a 'fiedler-mi' order is still to be chosen (the first solve or resolve_order() chooses it).
        """

    def resolve_order(
        self, max_bond: int, warmup_bond: int = 0, noise: Sequence[float] = []
    ) -> None:
        """
        Choose a 'fiedler-mi' order now: the probe solve (at reorder_probe_bond, or max(16, max_bond // 8) and at most max_bond; this warm-up and noise schedule), then the Fiedler order of its mutual information. A no-op once the order is fixed. compute() does it itself; call it before building a trial for trial_mps(), which takes isometries in site order. Running the probe drops a retained MPS. COLLECTIVE under MPI.
        """

    def compute(
        self,
        max_bond: int,
        n_sweeps: int,
        warmup_bond: int = 0,
        e_conv: float = 0.0,
        noise: Sequence[float] = [],
        e_conv_min_sweeps: int = 0,
    ) -> tuple:
        """
        Run the DMRG and retain the converged MPS (drops a previous one). One sweep = one direction (Block2 counting); a full round trip is 2 sweeps. Returns (energy, discarded_weight): the lowest sweep energy (incl. ecore) and the final sweep's max discarded weight — the pair a bond-dimension extrapolation needs. e_conv > 0: stop early once BOTH sweep directions move less than it against their own predecessor (n_sweeps = maximum; a warning is logged if never met — see converged()). Consecutive halves end at opposite ends of the chain, whose bond-energy floors differ, so comparing them reads dE = 0 on a state that is still improving; and one direction can settle while the other descends, so both are checked. e_conv_min_sweeps: run at least this many sweeps before e_conv may fire — a floor for runs that must get a minimum amount of optimization whatever the criterion says. noise: per-sweep perturbative-noise amplitudes (sweep s uses noise[s], later sweeps 0) — deterministic escape from non-global two-site fixed points. The final sweep always runs without noise: a schedule of n_sweeps entries or more is cut to its first n_sweeps - 1 (fit_noise_schedule). Typical: [1e-4]*4 + [1e-5]*2. Empty = off.
        """

    def project(
        self,
        max_bond: int,
        n_sweeps: int,
        e_conv: float = 0.0,
        noise: Sequence[float] = [],
        e_conv_min_sweeps: int = 0,
    ) -> tuple:
        """
        Project the retained MPS to a different bond dimension (up or down) and re-optimize: resumes sweeping from the retained state (no warm-up) with the new max_bond — the first sweep's decimation performs the projection, the remaining sweeps re-optimize (a bond dimension grows by at most 4x per sweep). The projected state replaces the retained MPS. Returns (energy, discarded_weight) like compute(); e_conv, e_conv_min_sweeps and noise work as in compute(). WARNING: projecting UP preserves the current basin (issue #5) — without a noise schedule it is only sound from a state already known to be converged. Throws without a retained MPS.
        """

    @overload
    def restart(
        self,
        h1e: Annotated[
            NDArray[np.float64],
            {"shape": (None, None), "order": "C", "writable": False},
        ],
        g2e: Annotated[
            NDArray[np.float64],
            {"shape": (None, None, None, None), "order": "C", "writable": False},
        ],
        ecore: float,
        n_elec: int,
        two_sz: int,
        max_bond: int,
        n_sweeps: int,
        e_conv: float = 0.0,
        noise: Sequence[float] = [],
        nroots: int | None = None,
        weights: Sequence[float] | None = None,
    ) -> tuple:
        """
        Restart on new integrals, reusing the retained MPS's isometries as the warm-up seed. The renormalized operator blocks are rebuilt from the new Hamiltonian (they have to be — they were renormalized against the old one), so only the MPS shape carries over. This is the CASSCF macroiteration path: after an orbital rotation the correlation structure barely moves, so the previous ones beat a cold warm-up, and the trial warm-up is itself cheaper (no per-site block-Hamiltonian eigensolve). The active space (norb / n_elec / two_sz) must match the retained MPS. Returns (energy, discarded_weight) like compute(). Throws without a retained MPS. `noise` is compute()'s per-sweep schedule and matters MORE here: trial-start starts inside the previous state's basin by construction, which is the point when the orbitals barely moved and a liability when the retained state was itself trapped. nroots: the root count from this run on, with weights (None: equal ones); weights alone: new weights for the current roots. The first min(old, new) retained roots seed the run, the others start cold.
        """

    @overload
    def restart(
        self,
        h1e_a: Annotated[
            NDArray[np.float64],
            {"shape": (None, None), "order": "C", "writable": False},
        ],
        h1e_b: Annotated[
            NDArray[np.float64],
            {"shape": (None, None), "order": "C", "writable": False},
        ],
        g2e_aa: Annotated[
            NDArray[np.float64],
            {"shape": (None, None, None, None), "order": "C", "writable": False},
        ],
        g2e_ab: Annotated[
            NDArray[np.float64],
            {"shape": (None, None, None, None), "order": "C", "writable": False},
        ],
        g2e_bb: Annotated[
            NDArray[np.float64],
            {"shape": (None, None, None, None), "order": "C", "writable": False},
        ],
        ecore: float,
        n_elec: int,
        two_sz: int,
        max_bond: int,
        n_sweeps: int,
        e_conv: float = 0.0,
        noise: Sequence[float] = [],
        nroots: int | None = None,
        weights: Sequence[float] | None = None,
    ) -> tuple:
        """
        Unrestricted restart(): separate alpha/beta blocks, otherwise identical to the restricted overload. The retained MPS must itself come from an unrestricted session — restart() cannot switch flavour.
        """

    def export_isometries(self) -> dict:
        """
        The retained MPS's environment isometries, sites 1..K-2: a state dict (layout 'blocks', gauge 'right') with no centre, a basis and not a state. Feeding it back to trial_mps() on a fresh session is the round trip that gates the trial path. Throws without a retained MPS.
        """

    def export_state(self, root: int = 0) -> dict:
        """
        Root `root` of the retained MPS as a state dict (layout 'blocks'): 'sym', 'norb', 'target' (N, 2Sz), 'gauge', 'order' (the orbital each site holds, None without reordering) and 'reorder' (the setting that chose it); 'bonds', per bond None or its sector table [(N, 2Sz, len), ...]; 'sites', per site None or its isometry blocks [(n, block, kept, array), ...], array |block| x |kept|; 'centre', the blocks [(l, c1, c2, r, array), ...] of Psi(l, c1, c2, r). A sweep half leaves one side fresh, so the gauge follows the parity of the sweep count: 'right' (ended backward) gives the centre over sites 0, 1 and the environment isometries 2..norb-2, 'left' (ended forward) the system isometries 1..norb-3 and the centre over sites norb-2, norb-1. A bond is labelled by the orbitals it spans: those left of it on the centre's left, those right of it on its right. exa_dmrg.state.Mps.from_engine() assembles the right-canonical dense MPS. A spin-adapted session exports the U(1) MPS of the state's 2Sz = 2S member. Throws without a retained MPS and on a centre that is not at a chain end.
        """

    def export_states(self) -> list:
        """
        Every root of the retained MPS as export_state() gives it, in energy order: one state dict per root over the same isometries.
        """

    def trial_mps(
        self,
        chain: dict,
        max_bond: int,
        n_sweeps: int,
        e_conv: float = 0.0,
        tol: float = 1e-10,
        noise: Sequence[float] = [],
    ) -> tuple:
        """
        Take an isometry chain built outside the engine and sweep from it: a state dict without a centre, export_isometries()'s or exa_dmrg.state.Mps.isometries()'s (the CI/CISD starting guess). The renormalized blocks are built by the warm-up against this session's integrals; only the isometries are taken. The chain is checked first (state::validate: bond tables, labels, every entry finite, orthonormality to `tol`; for the dense layout also no weight outside the allowed blocks), and a bad one raises before the session is touched. Drops a previously retained MPS like compute(). Returns (energy, discarded_weight). Under MPI every rank must pass the same chain. `noise` is compute()'s per-sweep schedule.
        """

    def save_isometries(self, dir: str) -> None:
        """
        Write the retained MPS's environment isometries in their stored block-sparse form, one file per site under `dir` (replaced as a whole) — the restart point of a run longer than one job — with the retained state when the last run ended backward (at bond 0) and the last run's energy. Only rank 0 writes; not collective. Throws without a retained MPS.
        """

    def set_checkpoint(self, dir: str) -> None:
        """
        Checkpoints for the runs that follow: after every half of a solving sweep, rank 0 saves the isometries that half produced to `dir` (the system isometries after a forward half, the environment isometries after a backward one; trial_isometries() continues from either), the state at the half's last bond and the run's lowest energy so far. An empty string turns them off.
        """

    def trial_isometries(
        self,
        dir: str,
        max_bond: int,
        n_sweeps: int,
        e_conv: float = 0.0,
        noise: Sequence[float] = [],
    ) -> tuple:
        """
        trial_mps() from save_isometries()'s or a checkpoint's files: every rank reads them, and they must come from a session of the same orbital count, target and orbital order. A saved state seeds the first bond. On the saved run's integrals, weights and max_bond the run continues it: the energy is the lowest over both parts. Returns (energy, discarded_weight).
        """

    def overlap(
        self, a: object, b: object, gpu: bool | None = None, tol: float = 1e-10
    ) -> float:
        """
        <a|b> of two MPS, computed in the engine on its block-sparse form. Each of a and b is a Dmrg (its retained state, read in place; OOC included) or a state dict with a centre (export_state(), exa_dmrg.state.Mps.export_state()). Runs on this session's device when it has gpu=True and one is present, else on the host; gpu= overrides. Signed and not normalized. States in different (N, 2Sz) sectors give 0; different orbital counts, or two recorded orbital orders that differ, raise. A state dict is checked first (state::validate; for the dense layout also no entry outside its sector above tol). Not collective.
        """

    def make_rdm1(
        self, spin_traced: bool = False, root: int = 0, average: bool = False
    ) -> object:
        """
        Spin-resolved 1-RDMs (dm1a, dm1b) of root `root` of the retained MPS, pyscf make_rdm1s convention: dm1[p,q] = <a^+_q a_p>. spin_traced=True: their sum dm1a + dm1b, one array (pyscf make_rdm1). average=True: the state-averaged RDMs, sum_i w_i of every root's (weights()). Lazy + cached. COLLECTIVE under MPI (every rank must call; each returns the full RDMs).
        """

    def make_rdm2(
        self, spin_traced: bool = False, root: int = 0, average: bool = False
    ) -> object:
        """
        Spin-resolved 2-RDMs (dm2aa, dm2ab, dm2bb) of root `root` of the retained MPS, pyscf make_rdm12s convention: dm2ab[p,q,r,s] = <a^+_pa a^+_rb a_sb a_qa>. Feed pyscf.fci.spin_op.spin_square_general directly. spin_traced=True: the spin-traced 2-RDM dm2aa + dm2bb + dm2ab + dm2ab.transpose(2, 3, 0, 1), one array (pyscf make_rdm12). average=True: the state-averaged RDMs (see make_rdm1). Lazy + cached. COLLECTIVE under MPI (every rank must call; each returns the full RDMs).
        """

    def measure_s2(
        self,
        ab_ovlp: Annotated[
            NDArray[np.float64],
            {"shape": (None, None), "order": "C", "writable": False},
        ]
        | None = None,
        root: int = 0,
    ) -> float:
        """
        <S^2> of root `root` of the retained MPS. Without ab_ovlp: the same-spatial-basis convention (root 0: the cheap sweep pass, another root: its RDMs; NOT physical for UHF orbitals). With ab_ovlp = the alpha/beta active-MO overlap W = C_a^T S_AO C_b (norb x norb): the PHYSICAL <S^2> via the RDM contraction (pyscf spin_square_general). COLLECTIVE under MPI when it reads the RDMs.
        """

    def mutual_information(self, spin_orbital: bool = False) -> NDArray[np.float64]:
        """
        Orbital-pair mutual information I_pq = 0.5*(S1_p + S1_q - S2_pq) in nats (Block2/QCMaquis convention). spin_orbital=True: 2K x 2K over spin orbitals (index p*2+s, s: 0 = alpha). Lazy RDM pass + cached. COLLECTIVE under MPI.
        """

    def orbital_entropy(self) -> list[float]:
        """
        Single-orbital von-Neumann entropies of the retained MPS (nats, one per SPATIAL orbital).
        """

    def spin_orbital_entropy(self) -> list[float]:
        """
        Single-SPIN-orbital von-Neumann entropies of the retained MPS (nats, 2·norb values, index i*2+s with s: 0 = alpha, 1 = beta).
        """

    def discarded_weight(self) -> float:
        """
        Max discarded weight of the last compute()'s final sweep (NaN before any).
        """

    def energies(self) -> list[float]:
        """
        The last compute()'s root energies (incl. ecore) at its bond of the lowest state-averaged energy, in energy order; compute() returns their weighted sum. Empty before any.
        """

    def weights(self) -> list[float]:
        """
        The weights of the last compute()'s roots in the state-averaged density matrix, summing to 1.
        """

    def sweeps_done(self) -> int:
        """
        Sweeps the last compute() actually executed (< n_sweeps on early convergence).
        """

    def sweep_energies(self) -> list[float]:
        """
        The last compute()'s sweeps, each its lowest state-averaged bond energy (incl. ecore), in order; a run from a save lists its own sweeps only. Empty before any.
        """

    def converged(self) -> bool:
        """
        Whether the last compute() met its e_conv criterion (False when e_conv was off).
        """

    def cleanup(self) -> None:
        """
        Drop the retained MPS (frees RAM and removes the OOC scratch directory).
        """

    def has_mps(self) -> bool:
        """Whether a converged MPS is currently retained."""

    def can_restart(
        self,
        norb: int,
        n_elec: int,
        two_sz: int,
        sym: str = "u1",
        uhf: bool = False,
        order: Sequence[int] | None = None,
    ) -> bool:
        """
        Whether restart() may reuse the retained MPS for a solve of this active space (norb), target (n_elec, two_sz; 2S for sym="su2"), symmetry, integral flavour (uhf) and orbital order (site k holds orbital order[k]; None or the identity for the orbitals' own order). False without a retained MPS. A different order would make every isometry describe another orbital with the dimensions still lining up, which the run cannot detect.
        """

def overlap(a: object, b: object, gpu: bool | None = None, tol: float = 1e-10) -> float:
    """
    Dmrg.overlap without a session: <a|b> in the engine, on the current device when one is present (gpu=False for the host). What Mps.overlap calls.
    """

def gpu_vram_peak_mib() -> float: ...
def gpu_gemm_flops() -> float:
    """Cumulative FP64 GEMM work (2mnk) executed by the device matvec."""

def gpu_pool_peak_mib() -> float: ...
def device_collective_transport() -> str: ...
def nccl_skip_reason() -> str: ...
def gpu_device_count() -> int:
    """
    Devices this process can see (0 without one, and in a build without the GPU backend).
    """

def gpu_pci_bus_id(ordinal: int) -> str:
    """
    PCI bus id of visible device `ordinal` ('0000:65:00.0'), '' when there is no such device. Selects no device. The identity of a card across processes: a launcher that masks each rank to its own card numbers every rank's card 0.
    """

def local_gpu_device(comm: mpi4py.MPI.Comm | None = None) -> int:
    """
    The device gpu_device="auto" takes on this rank: -1 (the runtime default) when the communicator has one rank, else the rank's index on its node, or 0 when it sees exactly one device. COLLECTIVE the first time for a communicator (the engine duplicates it and splits it by node).
    """

def fiedler_order(
    interaction: Annotated[
        NDArray[np.float64], {"shape": (None, None), "order": "C", "writable": False}
    ],
) -> list[int]:
    """
    The orbital order reorder='fiedler' and 'fiedler-mi' use: the indices sorted by the Fiedler vector (second-smallest eigenvector) of the Laplacian diag(sum_q I_pq) - I, i.e. column 1 of numpy.linalg.eigh(L)[1] (same row sums, LAPACK dsyevd on the lower triangle). Components within 1e-10 * max|f| of the first of their group are tied and keep ascending index, so the order does not depend on the LAPACK build. On `fiedler-mi`, the mutual information of the probe separates equivalent orbitals by about 1e-10 to 1e-8 (N₂/6-31G CAS(10,8) at 2.4 Å), above the tie tolerance, so the order can still differ from build to build; see #177.
    """

@overload
def exchange_interaction_matrix(
    h1e: Annotated[
        NDArray[np.float64], {"shape": (None, None), "order": "C", "writable": False}
    ],
    g2e: Annotated[
        NDArray[np.float64],
        {"shape": (None, None, None, None), "order": "C", "writable": False},
    ],
) -> NDArray[np.float64]:
    """
    The interaction matrix reorder='fiedler' orders by: K_pq = |h1e_pq| * 1e-7 + |(pq|qp)|, from the dense norb x norb and norb^4 (chemist notation) integrals.
    """

@overload
def exchange_interaction_matrix(
    h1e_a: Annotated[
        NDArray[np.float64], {"shape": (None, None), "order": "C", "writable": False}
    ],
    h1e_b: Annotated[
        NDArray[np.float64], {"shape": (None, None), "order": "C", "writable": False}
    ],
    g2e_aa: Annotated[
        NDArray[np.float64],
        {"shape": (None, None, None, None), "order": "C", "writable": False},
    ],
    g2e_ab: Annotated[
        NDArray[np.float64],
        {"shape": (None, None, None, None), "order": "C", "writable": False},
    ],
    g2e_bb: Annotated[
        NDArray[np.float64],
        {"shape": (None, None, None, None), "order": "C", "writable": False},
    ],
) -> NDArray[np.float64]:
    """
    The unrestricted interaction matrix: the restricted one of h1e_a + h1e_b and g2e_aa + 2 g2e_ab + g2e_bb.
    """

def fit_noise_schedule(
    noise: Sequence[float], n_sweeps: int, cut: bool = True
) -> list[float]:
    """
    The noise schedule a run of n_sweeps sweeps uses: amplitudes finite and >= 0, and the final sweep without noise. A schedule of n_sweeps entries or more is cut to its first n_sweeps - 1 (cut=True, what every run does) or refused with ValueError (cut=False).
    """
