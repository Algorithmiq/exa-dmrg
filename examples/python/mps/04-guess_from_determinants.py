"""A guess written by hand: determinants -> MPS -> the chain the engine starts from.

    python 04-guess_from_determinants.py

The determinant list is the interchange format, so an SCI code's output (Dice, Arrow), an
internal CISD and a hand-built guess are the same object from here on -- nothing about this path
is pyscf's. One row per determinant, one occupation per orbital:

    0 = empty      1 = alpha      2 = beta      3 = doubly

One constraint, and it is the only one: the last orbital must appear in all four occupations
across the list, because the engine chains a trial chain onto a block whose basis is exactly
those four states. A guess that never populates it is refused rather than renormalized against a
mislabelled basis.
"""

import numpy

from gpu_dmrg.mps_state import Mps

NORB = 7                                        # H2O/STO-3G, 10 electrons

#                     orbital:  0  1  2  3  4  5  6
HF = [3, 3, 3, 3, 3, 0, 0]                     # five doubly occupied, two empty
A_TO_5 = [3, 3, 3, 3, 2, 1, 0]                 # one alpha moved from orbital 4 to 5
A_TO_6 = [3, 3, 3, 3, 2, 0, 1]                 # ... to 6: orbital 6 is now alpha
B_TO_6 = [3, 3, 3, 3, 1, 0, 2]                 # ... a beta:      orbital 6 is beta
AB_TO_6 = [3, 3, 3, 3, 0, 0, 3]                # ... both:        orbital 6 is doubly

# ---- a guess that never populates the last orbital: refused
narrow = Mps.from_ci((numpy.array([HF, A_TO_5], dtype=numpy.uint8),
                      numpy.array([0.97, 0.20])), NORB, source='hand-built, narrow')
print('narrow guess  %r' % narrow)
print('              last bond %s' % narrow.bond_qs[-2])
try:
    narrow.to_chain()
except ValueError as e:
    print('              to_chain refused: %s' % str(e).split('. ')[0].split(': ', 1)[1])

# ---- the same guess, extended until orbital 6 appears empty, alpha, beta and doubly
dets = numpy.array([HF, A_TO_5, A_TO_6, B_TO_6, AB_TO_6], dtype=numpy.uint8)
coeff = numpy.array([0.97, 0.20, 0.08, 0.08, 0.03])
coeff /= numpy.linalg.norm(coeff)               # site 0 carries whatever norm you hand in, so an
mps = Mps.from_ci((dets, coeff), NORB, source='hand-built')   # unnormalized guess shows up there
chain = mps.to_chain()
print('\nfull guess    %r' % mps)
print('              last bond %s' % mps.bond_qs[-2])
print('              to_chain OK, %d sites, C shapes %s'
      % (len(chain), ', '.join('%dx%d' % c.shape for c, _, _ in chain)))
print('              canonical %.1e   discarded %.1e'
      % (max(mps.canonical_error()), mps.meta['discarded']))
print('\nHand it to a fresh session with Dmrg.trial_mps(chain, max_bond, n_sweeps) -- see 05.')
