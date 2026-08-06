
import pyscf
from pyscf import gto, scf, mcscf, ao2mo
from pyscf.tools import fcidump


mol = gto.M(
    atom = 'N 0 0 0; N 0 0 1.098',
    basis = 'cc-pvdz',
    verbose = 2,
)

mf = scf.RHF(mol).run()     # spin != 0, so pyscf gives ROHF: one spatial orbital set

# 6 orbitals, 8 electrons -> nelecas = (5, 3) at 2Sz = 2
mycas_ref = mcscf.CASCI(mf, 6, 6)
mo = mycas_ref.sort_mo([4,5,6,7,8,16], base=0)

fcidump.from_mcscf(mycas_ref, 'n2_6e6o_ccpvdz.fcidump')



# Read in

data = fcidump.read("n2_6e6o_ccpvdz.fcidump")
print(data.keys())
h1e = data["H1"]  # 1-electron integrals
h2e = data["H2"]  # 2-electron integrals
ecore = data["ECORE"]  # Core nuclear repulsion energy
nmo = data["NORB"]  # Number of molecular orbitals
nelec = data["NELEC"]  # Number of electrons

print(h1e.shape, h2e.shape, ecore, nmo, nelec)
h2e_restored = ao2mo.restore(1, h2e, nmo)  # restore to full 4-index tensor
print(h1e.shape, h2e_restored.shape, ecore, nmo, nelec)