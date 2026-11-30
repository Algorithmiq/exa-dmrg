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

"""Write an unrestricted FCIDUMP in the index convention SBD's `_UHF`/`_UHFCPLX` build expects.

The outbound half of the starting-guess path: it takes the active space a `UCASCI`/`UCASSCF`
hands over — `(h1e_a, h1e_b)` + `(eri_aa, eri_ab, eri_bb)` — out to an external SCI solver
whose wavefunction then starts the sweep. Its own module because it shares nothing with the
fcisolver, and the format is SBD's, not one the engine reads.

The index convention is the delicate part and lives in `_interleaved`: a wrong one writes a
well-formed file that another program reads happily and answers wrongly, so it is round-trip
gated in `tests/test_unrestricted_fcidump.py`.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, TextIO

from pyscf import ao2mo

if TYPE_CHECKING:
    import numpy as np

__all__ = ["unrestricted_FCIDUMP"]

DEFAULT_FLOAT_FORMAT = "%24.16f"
TOL = 1e-15


def _interleaved(p: int, spin: int) -> int:
    """1-indexed FCIDUMP label for spatial orbital ``p`` (0-indexed) with spin ``spin`` (0=alpha, 1=beta).

    Matches ``sbd::twoInt``/``oneInt``'s ``_UHF`` indexing (``include/sbd/chemistry/basic/integrals.h``):
    given the 0-indexed label ``idx = i - 1`` SBD receives after ``makeintegrals.h`` subtracts 1 from the
    raw FCIDUMP index, it recovers ``spin = idx % 2`` and ``spatial = idx / 2`` -- i.e. spin alternates
    every index, one spatial orbital at a time (1,2 = orbital 0 alpha/beta; 3,4 = orbital 1 alpha/beta; ...).
    This is *not* the Qiskit-fermions convention (contiguous alpha block, then contiguous beta block).
    """
    return 2 * p + spin + 1


def unrestricted_FCIDUMP(
    h1: tuple[np.ndarray, np.ndarray],
    h2: tuple[np.ndarray, np.ndarray, np.ndarray],
    nelec: tuple[int, int],
    filename: str | Path,
    h0: float = 0.0,
    tol: float = TOL,
) -> None:
    """Write an unrestricted FCIDUMP file.

    In the index convention SBD's ``_UHF``/``_UHFCPLX`` build expects (see ``_interleaved``
    above), not the Qiskit-fermions block-offset convention.

    Args:
        h1: ``(h1_a, h1_b)``, each a dense ``(ncas, ncas)`` one-body integral array.
        h2: ``(h2_aa, h2_ab, h2_bb)``, each a dense ``(ncas, ncas, ncas, ncas)``
            two-body integral array (chemist notation). ``h2_aa``/``h2_bb`` must
            already have the usual real 8-fold permutational symmetry; ``h2_ab``
            only the within-pair (4-fold) symmetry, since alpha and beta orbitals
            aren't interchangeable.
        nelec: (n_alpha, n_beta) electron counts.
        filename: output path.
        h0: core/constant energy written to the file as-is.
        tol: integrals with ``abs(value) <= tol`` are dropped.
    """
    if len(h1) != 2:
        raise TypeError("expected h1 as a 2-tuple (h1_a, h1_b)")
    if len(h2) != 3:
        raise TypeError("expected h2 as a 3-tuple (h2_aa, h2_ab, h2_bb)")

    h1_a, h1_b = h1
    h2_aa, h2_ab, h2_bb = h2
    na, nb = nelec
    ncas = h1_a.shape[0]

    g2e_aa = ao2mo.restore(8, h2_aa, ncas)
    g2e_ab = ao2mo.restore(4, h2_ab, ncas)
    g2e_bb = ao2mo.restore(8, h2_bb, ncas)

    header = _write_header(ncas, na, nb)
    with Path(filename).open("w") as f:
        f.write(header)
        _write_eri_same_spin(
            f, g2e_aa, ncas, spin=0, tol=tol, float_format=DEFAULT_FLOAT_FORMAT
        )
        _write_eri_mixed_spin(
            f, g2e_ab, ncas, tol=tol, float_format=DEFAULT_FLOAT_FORMAT
        )
        _write_eri_same_spin(
            f, g2e_bb, ncas, spin=1, tol=tol, float_format=DEFAULT_FLOAT_FORMAT
        )
        _write_hcore(f, h1_a, ncas, spin=0, tol=tol, float_format=DEFAULT_FLOAT_FORMAT)
        _write_hcore(f, h1_b, ncas, spin=1, tol=tol, float_format=DEFAULT_FLOAT_FORMAT)
        output_format = DEFAULT_FLOAT_FORMAT + "    0    0    0    0\n"
        f.write(output_format % h0)


def _write_eri_same_spin(
    fout: TextIO,
    eri: np.ndarray,
    nmo: int,
    spin: int,
    tol: float = TOL,
    float_format: str = DEFAULT_FLOAT_FORMAT,
) -> None:
    """Write an 8-fold-symmetric same-spin (aa or bb) block with interleaved spin-orbital indices."""
    npair = nmo * (nmo + 1) // 2
    output_format = float_format + " %4d %4d %4d %4d\n"
    if eri.size != npair * (npair + 1) // 2:
        raise ValueError(
            f"same-spin ERI is not 8-fold packed for nmo={nmo}: size {eri.size}"
        )
    ij = 0
    ijkl = 0
    for i in range(nmo):
        for j in range(i + 1):
            kl = 0
            for k in range(i + 1):
                for l in range(k + 1):  # noqa: E741 -- ijkl are the chemistry indices
                    if ij >= kl:
                        if abs(eri[ijkl]) > tol:
                            fout.write(
                                output_format
                                % (
                                    eri[ijkl],
                                    _interleaved(i, spin),
                                    _interleaved(j, spin),
                                    _interleaved(k, spin),
                                    _interleaved(l, spin),
                                )
                            )
                        ijkl += 1
                    kl += 1
            ij += 1


def _write_eri_mixed_spin(
    fout: TextIO,
    eri: np.ndarray,
    nmo: int,
    tol: float = TOL,
    float_format: str = DEFAULT_FLOAT_FORMAT,
) -> None:
    """Write the alpha-beta (pq_alpha|rs_beta) block with interleaved spin-orbital indices."""
    npair = nmo * (nmo + 1) // 2
    output_format = float_format + " %4d %4d %4d %4d\n"
    if eri.size != npair**2:
        raise ValueError(
            f"alpha-beta ERI is not 4-fold packed for nmo={nmo}: size {eri.size}"
        )
    ij = 0
    for i in range(nmo):
        for j in range(i + 1):
            kl = 0
            for k in range(nmo):
                for l in range(k + 1):  # noqa: E741 -- ijkl are the chemistry indices
                    if abs(eri[ij, kl]) > tol:
                        fout.write(
                            output_format
                            % (
                                eri[ij, kl],
                                _interleaved(i, 0),
                                _interleaved(j, 0),
                                _interleaved(k, 1),
                                _interleaved(l, 1),
                            )
                        )
                    kl += 1
            ij += 1


def _write_hcore(
    fout: TextIO,
    h: np.ndarray,
    nmo: int,
    spin: int,
    tol: float = TOL,
    float_format: str = DEFAULT_FLOAT_FORMAT,
) -> None:
    h = h.reshape(nmo, nmo)
    output_format = float_format + " %4d %4d  0  0\n"
    for i in range(nmo):
        for j in range(i + 1):
            if abs(h[i, j]) > tol:
                fout.write(
                    output_format
                    % (h[i, j], _interleaved(i, spin), _interleaved(j, spin))
                )


def _write_header(ncas: int, na: int, nb: int) -> str:
    """FCIDUMP header.

    NORB is the spatial-orbital count -- SBD's ``_UHF`` build reads NORB/NELEC only and infers the
    interleaved spin-orbital layout from the compile-time macro, not from any header field (there
    is no runtime format flag SBD checks, e.g. IUHF is never read).
    """
    header = f" &FCI NORB= {ncas:3d},NELEC= {na + nb:4d},MS2= {na - nb:4d},\n"
    header += " &END\n"
    return header
