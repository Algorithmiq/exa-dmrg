// The spin-adapted chain expansion (matvec/expander.hpp): a bond's terms, their GEMM chains with the
// recoupling weight on each reduction, and the replicated preconditioner diagonal.
#include <algorithm>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include "compop/heff/matvec_su2.hpp"
#include "compop/matvec/expander.hpp"

namespace compop {

namespace {
// Entry lookup by flat start offset.
struct EntryIndex {
    std::map<int, int> by_start;
    explicit EntryIndex(const CoupledBasis& cb) {
        for (int i = 0; i < static_cast<int>(cb.e.size()); ++i)
            by_start[cb.e[static_cast<std::size_t>(i)].start] = i;
    }
    const CoupledEntry& at(const CoupledBasis& cb, int start) const {
        return cb.e[static_cast<std::size_t>(by_start.at(start))];
    }
};
} // namespace

SU2ChainExpander::SU2ChainExpander(const SymmetryRules& rules, const SU2Heff& h) : rules_(rules), h_(h) {
    if (!rules.spin_adapted())
        throw std::runtime_error("compop: the spin-adapted chain expansion needs the SU(2) rules");
}

void SU2ChainExpander::prepare() {
    if (prepared_)
        return;
    const SU2Heff& h = h_;
    layout_ = psi_layout_su2(h);
    // (o1, o2) → packed σ offset (−1 outside the layout), as a table
    sig_off_.assign(h.cbL.e.size() * h.cbR.e.size(), -1);
    for (const PsiLayout::Blk& b : layout_.blk)
        sig_off_[static_cast<std::size_t>(b.li) * h.cbR.e.size() + static_cast<std::size_t>(b.rj)] = b.off;
    // the identity on the L block, for the terms whose both blocks are the identity
    identity_L_ = BlockSparseOp{};
    for (int s = 0; s < static_cast<int>(h.Lsecs.size()); ++s) {
        const int n = h.Lsecs[static_cast<std::size_t>(s)].len;
        DenseMatrix I(n, n, 0.0);
        for (int x = 0; x < n; ++x)
            I(x, x) = 1.0;
        identity_L_.bra.push_back(s);
        identity_L_.ket.push_back(s);
        identity_L_.blk.push_back(std::move(I));
    }
    // entries by block sector, both sides, for the chain enumeration
    entL_.assign(h.Lsecs.size(), {});
    entR_.assign(h.Rsecs.size(), {});
    for (int i = 0; i < static_cast<int>(h.cbL.e.size()); ++i)
        entL_[static_cast<std::size_t>(h.cbL.e[static_cast<std::size_t>(i)].bsec)].push_back(i);
    for (int i = 0; i < static_cast<int>(h.cbR.e.size()); ++i)
        entR_[static_cast<std::size_t>(h.cbR.e[static_cast<std::size_t>(i)].bsec)].push_back(i);
    // which entry pairs lie in the target sector — one table instead of a fusion per candidate
    const int nEL = static_cast<int>(h.cbL.e.size()), nER = static_cast<int>(h.cbR.e.size());
    in_target_.assign(static_cast<std::size_t>(nEL) * nER, 0);
    for (int a = 0; a < nEL; ++a)
        for (int b = 0; b < nER; ++b)
            in_target_[static_cast<std::size_t>(a) * nER + b] =
                in_target_su2(h.cbL.e[static_cast<std::size_t>(a)], h.cbR.e[static_cast<std::size_t>(b)], h.target);
    prepared_ = true;
}

void SU2ChainExpander::units(const TermList& terms, const Distribution& dist) {
    terms_ = &terms;
    owned_.clear();
    const int rank = dist.rank();
    for (std::size_t t = 0; t < terms.size(); ++t)
        if (terms[t].owner == rank)
            owned_.push_back(static_cast<long>(t));
}

// One term's chains, with U/V offsets local to the term and its operator blocks as local ids.
void SU2ChainExpander::expand(long u, UnitChains& tp) const {
    const SU2Heff& h = h_;
    const std::vector<PsiLayout::Blk>& pbs = layout_.blk; // li / rj: the L / R coupled entries
    const int nER = static_cast<int>(h.cbR.e.size());
    HTerm t = (*terms_)[static_cast<std::size_t>(owned_[static_cast<std::size_t>(u)])];
    if (!t.L && !t.R)
        t.L = &identity_L_; // an explicit operand: the plan has no Ψ → σ copy
    std::unordered_map<const DenseMatrix*, int> lop;
    auto opid = [&](const EffBlock& b) {
        auto it = lop.find(b.m);
        if (it != lop.end())
            return it->second;
        const int id = static_cast<int>(tp.ops.size());
        tp.ops.push_back({b.m->data().data(), static_cast<long>(b.rows) * b.cols, b.stub, b.id});
        lop.emplace(b.m, id);
        return id;
    };
    const std::vector<EffBlock> BL = effective_blocks_su2(rules_, t, true, h.Lsecs);
    const std::vector<EffBlock> BR = effective_blocks_su2(rules_, t, false, h.Rsecs);
    int lidx = -1; // index of the current L block in BL (part of the V slot key)
    // stage-1 slots: (Ψ block, output R block sector) → local U offset, ~Ψ offset when Ψ-backed
    std::map<std::pair<int, int>, long> uslot;
    // stage-2 slots: one per product op(L block) · U slot — every output entry pair the chain
    // reaches reads the same product, weighted on its own reduction
    std::map<std::pair<int, long>, long> vslot; // (L block index, U slot) → local V offset
    std::map<long, int> colorU, colorV;
    for (int pi = 0; pi < static_cast<int>(pbs.size()); ++pi) {
        const PsiLayout::Blk& pb = pbs[static_cast<std::size_t>(pi)];
        const CoupledEntry& e1 = h.cbL.e[static_cast<std::size_t>(pb.li)];
        const CoupledEntry& e2 = h.cbR.e[static_cast<std::size_t>(pb.rj)];
        lidx = -1;
        for (const EffBlock& L : BL) {
            ++lidx;
            if (L.ket != e1.bsec)
                continue;
            for (const EffBlock& R : BR) {
                if (R.ket != e2.bsec)
                    continue;
                const int rows = e1.len, kR = e2.len, colsU = h.Rsecs[static_cast<std::size_t>(R.bra)].len;
                for (int o1i : entL_[static_cast<std::size_t>(L.bra)]) {
                    const CoupledEntry& o1 = h.cbL.e[static_cast<std::size_t>(o1i)];
                    for (int o2i : entR_[static_cast<std::size_t>(R.bra)]) {
                        const CoupledEntry& o2 = h.cbR.e[static_cast<std::size_t>(o2i)];
                        if (!in_target_[static_cast<std::size_t>(o1i) * nER + o2i])
                            continue;
                        const double w = chain_weight_su2(rules_, h, t, e1, e2, o1, o2, L.bra, L.ket, R.bra, R.ket)
                                         * L.scale * R.scale;
                        if (w == 0.0)
                            continue;
                        // stage 1 (once per (Ψ block, R block)): U = Ψ · op(R)
                        long uo;
                        auto ui = uslot.find({pi, R.bra});
                        if (ui != uslot.end())
                            uo = ui->second;
                        else if (!R.m) {
                            uo = ~static_cast<long>(pb.off); // identity R: stage 2 reads the packed Ψ block
                            uslot[{pi, R.bra}] = uo;
                        }
                        else {
                            uo = tp.uloc;
                            tp.uloc += rows * colsU;
                            uslot[{pi, R.bra}] = uo;
                            // op(B) = (effective R block)ᵀ: the stored block untransposed when the
                            // effective block is its transpose, transposed otherwise
                            tp.g1.push_back(
                                {colorU[uo]++, rows, colsU, kR, pb.off, kR, 1.0, opid(R), R.cols, !R.tr, uo});
                        }
                        const bool upsi = uo < 0;
                        const long boff = upsi ? ~uo : uo;
                        const int soff = sig_off_[static_cast<std::size_t>(o1i) * nER + o2i];
                        if (!L.m) {
                            // identity L: the reduction reads the stage-1 slot (never Ψ-backed — a
                            // both-identity term carries the explicit identity operand)
                            tp.red.push_back({boff, soff, rows, colsU, w, true});
                            continue;
                        }
                        // stage 2 (once per product): V = op(L) · U; then σ(o1, o2) += w · V
                        const std::pair<int, long> vkey{lidx, uo};
                        long v;
                        auto vi = vslot.find(vkey);
                        if (vi != vslot.end())
                            v = vi->second;
                        else {
                            v = tp.vloc;
                            tp.vloc += o1.len * colsU;
                            vslot[vkey] = v;
                            tp.g2.push_back(
                                {colorV[v]++, o1.len, colsU, rows, opid(L), L.cols, L.tr, boff, v, 1.0, upsi});
                        }
                        tp.red.push_back({v, soff, o1.len, colsU, w, false});
                    }
                }
            }
        }
    }
}

DotBlockVec SU2ChainExpander::diagonal() const {
    // The diagonal of every Ψ block from the term list: only chains that return to the same
    // entry pair contribute — diagonal dot transitions, the diagonal (bra == ket) operator
    // blocks, the same coupled sectors — with the same weight as in apply_su2 (a transposed
    // partner has the same diagonal as its base term, and on the diagonal the swapped labels
    // coincide with the unswapped ones).
    const SU2Heff& h = h_;
    const EntryIndex iL(h.cbL), iR(h.cbR);
    DotBlockVec d = canonical_psi_su2(h);
    auto diag_of = [&](const BlockSparseOp* O, bool adjoint, int two_k, const std::vector<SecRange>& secs, int sec) {
        // the diagonal of the effective operator's (sec, sec) block; identity → ones
        std::vector<double> v(static_cast<std::size_t>(secs[static_cast<std::size_t>(sec)].len), 1.0);
        if (!O)
            return v;
        std::fill(v.begin(), v.end(), 0.0);
        for (int b = 0; b < O->nblocks(); ++b)
            if (O->bra[static_cast<std::size_t>(b)] == sec && O->ket[static_cast<std::size_t>(b)] == sec) {
                const DenseMatrix& m = O->blk[static_cast<std::size_t>(b)];
                const double c = adjoint ? rules_.adjoint(secs[static_cast<std::size_t>(sec)].q.two_sz,
                                                          secs[static_cast<std::size_t>(sec)].q.two_sz,
                                                          two_k)
                                         : 1.0;
                const bool compact = O->shell(); // a shell block is its diagonal, as a column
                for (int i = 0; i < m.rows(); ++i)
                    v[static_cast<std::size_t>(i)] = c * (compact ? m(i, 0) : m(i, i));
            }
        return v;
    };
    for (BlockVec& bv : d.blk)
        for (BlockVec::Blk& blk : bv.blocks) {
            const CoupledEntry& e1 = iL.at(h.cbL, blk.r0);
            const CoupledEntry& e2 = iR.at(h.cbR, blk.c0);
            const double jw_odd = e1.q.is_odd() ? -1.0 : 1.0;
            for (const HTerm& t : h.terms) {
                const double d1 = t.D1 ? (*t.D1)(e1.dot, e1.dot) : 1.0;
                const double d2 = t.D2 ? (*t.D2)(e2.dot, e2.dot) : 1.0;
                if (d1 == 0.0 || d2 == 0.0)
                    continue;
                const SZ& lq = h.Lsecs[static_cast<std::size_t>(e1.bsec)].q;
                const SZ& rq = h.Rsecs[static_cast<std::size_t>(e2.bsec)].q;
                const SymPayload& y = t.sym;
                const double f = rules_.block_dot(y.kL, y.kC1, y.kSys, lq, lq, e1.dot, e1.dot, e1.q, e1.q, true)
                                 * rules_.block_dot(y.kR, y.kC2, y.kEnv, rq, rq, e2.dot, e2.dot, e2.q, e2.q, false)
                                 * rules_.term(y.kSys, e1.q, e1.q, e2.q, e2.q, h.target);
                const double w = t.coeff * d1 * d2 * f * (t.sys_jw ? jw_odd : 1.0);
                if (w == 0.0)
                    continue;
                const std::vector<double> dl = diag_of(t.L, y.trL, y.kL, h.Lsecs, e1.bsec);
                const std::vector<double> dr = diag_of(t.R, y.trR, y.kR, h.Rsecs, e2.bsec);
                for (int i = 0; i < blk.m.rows(); ++i)
                    for (int j = 0; j < blk.m.cols(); ++j)
                        blk.m(i, j) += w * dl[static_cast<std::size_t>(i)] * dr[static_cast<std::size_t>(j)];
            }
        }
    return d;
}

DotBlockVec diagonal_su2(const SU2Heff& h) {
    return SU2ChainExpander(symmetry_rules(), h).diagonal();
}

} // namespace compop
