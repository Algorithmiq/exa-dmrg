#include "compop/core/site_su2.hpp"

#include "compop/core/explicit_su2.hpp"

namespace compop {
namespace {

// The table of site_su2(): the reduced operators of one orbital.
SiteSU2 build() {
    const SU2Basis b = explicit_su2_basis(1);
    const ExplicitBlock blk = build_explicit_block({0});
    const std::map<int, DenseMatrix> cre = cre_tensor(blk, 0);
    const std::map<int, DenseMatrix> des = des_tensor(blk, 0);
    SiteSU2 s;
    s.secs = b.secs;
    s.cre = su2_reduce(b, cre, 1, +1);
    s.des = su2_reduce(b, des, 1, -1);
    s.a0 = su2_reduce(b, couple_tensors(cre, 1, cre, 1, 0), 0, +2);
    s.b0 = su2_reduce(b, couple_tensors(cre, 1, des, 1, 0), 0, 0);
    s.b2 = su2_reduce(b, couple_tensors(cre, 1, des, 1, 2), 2, 0);
    return s;
}

} // namespace

const SiteSU2& site_su2() {
    static const SiteSU2 table = build();
    return table;
}

ReducedOp site_su2_hamiltonian(double h_pp, double v_pppp) {
    // Diagonal in the multiplets: the singly-occupied doublet carries h_pp, the doubly-occupied
    // state 2 h_pp + (pp|pp), the empty one nothing.
    ReducedOp h;
    h.two_k = 0;
    h.dn = 0;
    if (h_pp != 0.0)
        h.blocks[{SZ{1, 1}, SZ{1, 1}}] = DenseMatrix(1, 1, h_pp);
    const double d = 2.0 * h_pp + v_pppp;
    if (d != 0.0)
        h.blocks[{SZ{2, 0}, SZ{2, 0}}] = DenseMatrix(1, 1, d);
    return h;
}

} // namespace compop
