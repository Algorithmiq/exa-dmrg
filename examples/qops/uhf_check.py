"""UHF (spin-unrestricted) verification for the qops engine.

Three checks:
  1. DEGENERATE: feed a closed-shell system's RHF integrals as UHF (alpha=beta, ab=the same block).
     run_dmrg_qops_uhf must reproduce the restricted run_dmrg_qops energy (a plumbing check — the
     spin blocks are identical, so it only tests storage/accessor, not the spin pairing).
  2. REAL UHF: an open-shell system (O2 triplet), UHF orbitals -> spin-dependent MO integrals ->
     run_dmrg_qops_uhf, compared to pyscf FCI at the same (N, 2Sz). FCI is basis-invariant, so a
     correct spin pairing makes the DMRG (large bond) energy match FCI. THIS tests the pairing.
  3. FCIDUMP READER: write the same O2-triplet integrals as an IUHF=1 FCIDUMP (Molpro/Block2 block
     order aa|bb|ab|h_a|h_b|core), read it back through run_dmrg_qops_fcidump (-> read_fcidump's UHF
     branch) and compare to FCI. Validates the whole file->reader->engine chain.

Run inside the container:
    ./local/scripts/dev.sh exec 'DMRG_QOPS_GPU=1 PYTHONPATH=build python -u examples/qops/uhf_check.py'
"""

import numpy as np
from pyscf import ao2mo, fci, gto, scf

import _dmrg_qops as q

BD, SW = 400, 4


def restore4(eri, n):
    return np.ascontiguousarray(ao2mo.restore(1, eri, n), dtype=float)


def build_o2_uhf():
    """O2 triplet UHF -> spin-dependent MO integrals + the FCI reference energy."""
    mol = gto.M(atom="O 0 0 0; O 0 0 1.208", basis="sto-3g", spin=2, verbose=0)  # triplet
    n = mol.nao_nr()
    na, nb = mol.nelec  # (9, 7) for the triplet
    two_sz = na - nb
    ec = float(mol.energy_nuc())
    mf = scf.UHF(mol).run()
    Ca, Cb = mf.mo_coeff
    hcore = mf.get_hcore()
    ha = np.ascontiguousarray(Ca.T @ hcore @ Ca, dtype=float)
    hb = np.ascontiguousarray(Cb.T @ hcore @ Cb, dtype=float)
    gaa = restore4(ao2mo.kernel(mol, Ca), n)
    gbb = restore4(ao2mo.kernel(mol, Cb), n)
    # mixed block (electron-1 = alpha, electron-2 = beta): (pq|rs) with pq in Ca, rs in Cb.
    gab = np.ascontiguousarray(
        ao2mo.general(mol, (Ca, Ca, Cb, Cb), compact=False).reshape(n, n, n, n), dtype=float)
    # FCI reference (basis-invariant): the exact triplet energy, built in the alpha-MO basis.
    e_fci = fci.direct_spin1.kernel(ha, gaa, n, (na, nb), ecore=ec)[0]
    return dict(n=n, na=na, nb=nb, two_sz=two_sz, ec=ec,
                ha=ha, hb=hb, gaa=gaa, gbb=gbb, gab=gab, e_fci=e_fci)


# ---------------------------------------------------------------- 1. degenerate (alpha == beta)
def degenerate_check():
    mol = gto.M(atom="N 0 0 0; N 0 0 1.10", basis="sto-3g", spin=0, verbose=0)
    mf = scf.RHF(mol).run()
    n, ne = mol.nao_nr(), mol.nelectron
    C = mf.mo_coeff
    h = np.ascontiguousarray(C.T @ mf.get_hcore() @ C, dtype=float)
    g = restore4(ao2mo.kernel(mol, C), n)
    ec = float(mol.energy_nuc())
    e_r = q.run_dmrg_qops(h, g, ec, ne, 0, BD, SW, gpu=True)
    # same block for alpha/beta and the mixed ab block => must equal the restricted run
    e_u = q.run_dmrg_qops_uhf(h, h, g, g, g, ec, ne, 0, BD, SW, gpu=True)
    print(f"[degenerate] N2/STO-3G restricted={e_r:.10f}  uhf(alpha=beta)={e_u:.10f}  "
          f"dE={abs(e_r - e_u):.2e}", flush=True)
    return abs(e_r - e_u)


# ---------------------------------------------------------------- 2. real UHF vs FCI (O2 triplet)
def uhf_vs_fci(o2):
    e_qops = q.run_dmrg_qops_uhf(o2["ha"], o2["hb"], o2["gaa"], o2["gab"], o2["gbb"],
                                 o2["ec"], o2["na"] + o2["nb"], o2["two_sz"], BD, SW, gpu=True)
    print(f"[uhf-vs-fci] O2/STO-3G triplet  qops_uhf={e_qops:.10f}  FCI={o2['e_fci']:.10f}  "
          f"dE={abs(e_qops - o2['e_fci']):.2e}", flush=True)
    return abs(e_qops - o2["e_fci"])


# ---------------------------------------------------------------- 3. IUHF=1 FCIDUMP reader
def write_uhf_fcidump(path, o2):
    """Write an IUHF=1 FCIDUMP in Molpro/Block2 block order: aa|bb|ab|h_a|h_b|core, each block
    terminated by a '0.0 0 0 0 0' sentinel. aa/bb use 8-fold, ab 4-fold (no e1<->e2 swap)."""
    n, ec = o2["n"], o2["ec"]
    tol = 1e-14
    sep = " %.16g %4d %4d %4d %4d\n"

    def w2(fout, g, eightfold):
        for i in range(n):
            for j in range(i + 1):
                ij = i * (i + 1) // 2 + j
                for k in range(n):
                    for l in range(k + 1):
                        kl = k * (k + 1) // 2 + l
                        if eightfold and ij < kl:
                            continue  # aa/bb: also fold e1<->e2 (only unique ij>=kl)
                        v = g[i, j, k, l]
                        if abs(v) > tol:
                            fout.write(sep % (v, i + 1, j + 1, k + 1, l + 1))
        fout.write(sep % (0.0, 0, 0, 0, 0))

    def w1(fout, h):
        for i in range(n):
            for j in range(i + 1):
                if abs(h[i, j]) > tol:
                    fout.write(sep % (h[i, j], i + 1, j + 1, 0, 0))
        fout.write(sep % (0.0, 0, 0, 0, 0))

    with open(path, "w") as fout:
        orbsym = ",".join("1" for _ in range(n))
        fout.write(f" &FCI NORB={n},NELEC={o2['na'] + o2['nb']},MS2={o2['two_sz']},\n")
        fout.write(f"  ORBSYM={orbsym},\n  ISYM=1,\n  IUHF=1,\n &END\n")
        w2(fout, o2["gaa"], True)    # alpha-alpha
        w2(fout, o2["gbb"], True)    # beta-beta
        w2(fout, o2["gab"], False)   # alpha-beta (electron-1 alpha, electron-2 beta)
        w1(fout, o2["ha"])           # alpha 1e
        w1(fout, o2["hb"])           # beta 1e
        fout.write(sep % (ec, 0, 0, 0, 0))  # core energy


def fcidump_reader_check(o2):
    path = "/tmp/o2_uhf.fcidump"
    write_uhf_fcidump(path, o2)
    # run_dmrg_qops_fcidump reads N/MS2 from the header (n_elec defaults to -1) -> uses read_fcidump.
    e_file = q.run_dmrg_qops_fcidump(path, BD, SW)
    print(f"[uhf-fcidump] O2/STO-3G triplet  from IUHF=1 file={e_file:.10f}  FCI={o2['e_fci']:.10f}  "
          f"dE={abs(e_file - o2['e_fci']):.2e}", flush=True)
    return abs(e_file - o2["e_fci"])


if __name__ == "__main__":
    o2 = build_o2_uhf()
    d = degenerate_check()
    f = uhf_vs_fci(o2)
    r = fcidump_reader_check(o2)
    ok = d < 1e-8 and f < 1e-5 and r < 1e-5
    print(f"\n[uhf_check] degenerate dE={d:.2e} (<1e-8), uhf-vs-FCI dE={f:.2e} (<1e-5), "
          f"fcidump-reader dE={r:.2e} (<1e-5)  => {'PASS' if ok else 'FAIL'}", flush=True)
