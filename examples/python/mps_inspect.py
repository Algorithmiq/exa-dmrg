"""What is in this MPS file? — a reader for a chain somebody handed you.

    python -u <repo>/examples/python/mps_inspect.py [file.mps.npz]

With no argument it writes a CISD chain to a temporary file and reads that back, so the example
runs on its own. No engine and no GPU.

Reports the header, the sites present, every bond's quantum-number sectors, how much of the dense
tensor the blocks actually cover, and whether the chain can be measured or only seeded — which is
the question a file cannot answer by its size.
"""

import os
import sys
import tempfile
from collections import Counter

import numpy

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                os.pardir, os.pardir, 'python'))

import ci_to_mps                            # noqa: E402
import mps_io                                # noqa: E402
from mps_state import Mps                    # noqa: E402


def a_file():
    """No path given: make one, so this runs standalone."""
    from pyscf import ci, gto, scf
    mol = gto.M(atom='N 0 0 0; N 0 0 1.6', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run()
    norb = mf.mo_coeff.shape[1]
    mycisd = ci.CISD(mf).run()
    path = os.path.join(tempfile.gettempdir(), 'inspect_me.mps.npz')
    Mps.from_ci(ci_to_mps.cisd_dets(mycisd, tol=1e-12), norb).save(
        path, source='N2 STO-3G CISD', comment='written by mps_inspect.py')
    return path, True


path, temporary = (sys.argv[1], False) if len(sys.argv) > 1 else a_file()
mps = Mps.load(path)

print('file    %s  (%.1f KiB)' % (path, os.path.getsize(path) / 1024))
print('        %r' % mps)
print()
print('header')
for k in sorted(mps.meta):
    print('  %-14s %s' % (k, mps.meta[k]))

print()
print('sites   %d of %d present' % (len(mps.sites), mps.norb))
if not mps.is_complete:
    print('        missing %s' % [k for k in range(mps.norb) if mps.tensors[k] is None])

print()
print('%-5s %-16s %-7s %-8s %-8s %s' % ('site', 'shape', 'blocks', 'blk el', 'fill', 'sectors l/r'))
tot_b = tot_d = 0
for k in mps.sites:
    t = mps.tensors[k]
    blocks = mps_io.blocks_of(mps.bond_qs[k], mps.bond_qs[k + 1])
    el = sum((l1 - l0) * (r1 - r0) for _, (l0, l1), (r0, r1) in blocks)
    dense = int(numpy.prod(t.shape))
    tot_b += el
    tot_d += dense
    nl = len({q for q in mps.bond_qs[k]})
    nr = len({q for q in mps.bond_qs[k + 1]})
    print('%-5d %-16s %-7d %-8d %-8s %d / %d'
          % (k, '%dx4x%d' % (t.shape[0], t.shape[2]), len(blocks), el,
             '%.1f%%' % (100 * el / dense), nl, nr))
print('%-5s %-16s %-7s %-8d %-8s' % ('all', '', '', tot_b, '%.1f%%' % (100 * tot_b / tot_d)))

print()
print('bonds   (N, 2Sz) -> how many states carry it')
for k, q in enumerate(mps.bond_qs):
    if q is None:
        continue
    counts = Counter(q)
    shown = '  '.join('%s:%d' % (str(c).replace(' ', ''), n) for c, n in sorted(counts.items()))
    print('  %-3d dim %-4d %s' % (k, len(q), shown[:96] + ('...' if len(shown) > 96 else '')))

print()
if mps.is_complete:
    err = mps.canonical_error(side='right')
    print('canonical  right, max |X - I| = %.1e  (worst site %d)'
          % (max(err), int(numpy.argmax(err))))
else:
    print('canonical  not checkable: the chain is incomplete')

print('measurable %s' % mps.is_measurable)
if mps.is_measurable:
    print('           fci_dim %s string pairs%s'
          % (mps.fci_dim(),
             '' if mps.fci_dim() <= 100_000 else ' — above to_fcivec\'s default cap'))
else:
    try:
        mps.to_fcivec()
    except ValueError as e:
        print('           %s' % str(e).split('. ')[0].replace('Mps.to_fcivec: ', ''))

if temporary:
    os.remove(path)
