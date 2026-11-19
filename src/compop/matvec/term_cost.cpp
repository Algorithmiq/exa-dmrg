// The structural GEMM flops of U(1) terms (matvec/term_cost.hpp), the cost the S split places by.
#include "compop/matvec/term_cost.hpp"

#include <algorithm>
#include <array>

#include "compop/core/coupled.hpp"
#include "compop/core/matrix.hpp"
#include "compop/matvec/psi_layout.hpp"

namespace compop {

namespace {

constexpr int kDot = 4; // U(1) centre-site states

// The (c_in, c_out) transitions of a centre-site operator as U1ChainExpander reads them: hc reads
// O(c_in, c_out), else O(c_out, c_in); the identity for no operator.
void transitions(const DenseMatrix* O, bool hc, std::vector<std::array<int, 2>>& io) {
    io.clear();
    if (!O) {
        for (int c = 0; c < kDot; ++c)
            io.push_back({c, c});
        return;
    }
    for (int cout = 0; cout < kDot; ++cout)
        for (int cin = 0; cin < kDot; ++cin)
            if ((hc ? (*O)(cin, cout) : (*O)(cout, cin)) != 0.0)
                io.push_back({cin, cout});
}

// The blocks of an operator by input sector: for sector x the blocks o that read it and the sector
// they write (ket → bra, transposed for hc).
struct ByInput {
    std::vector<int> start;                // n + 1
    std::vector<std::array<int, 2>> items; // (block, output sector)
    void build(const BlockSparseOp& O, bool hc, int n) {
        start.assign(static_cast<std::size_t>(n) + 1, 0);
        const int nb = static_cast<int>(O.bra.size());
        for (int o = 0; o < nb; ++o)
            ++start[static_cast<std::size_t>(hc ? O.bra[o] : O.ket[o]) + 1];
        for (int x = 0; x < n; ++x)
            start[static_cast<std::size_t>(x) + 1] += start[static_cast<std::size_t>(x)];
        items.assign(static_cast<std::size_t>(nb), {0, 0});
        std::vector<int> fill(start.begin(), start.end() - 1);
        for (int o = 0; o < nb; ++o) {
            const int in = hc ? O.bra[o] : O.ket[o];
            const int out = hc ? O.ket[o] : O.bra[o];
            items[static_cast<std::size_t>(fill[static_cast<std::size_t>(in)]++)] = {o, out};
        }
    }
};

} // namespace

U1TermCost::U1TermCost(const SZ& target, const std::vector<SecRange>& Ls, const std::vector<SecRange>& Rs)
    : Ls_(Ls),
      Rs_(Rs),
      nL_(static_cast<int>(Ls.size())),
      nR_(static_cast<int>(Rs.size())),
      cohort_(16) {
    for (const PsiLayout::Blk& b : psi_layout_u1(target, Ls_, Rs_).blk)
        cohort_[static_cast<std::size_t>(b.cc)].push_back({b.li, b.rj});
}

// Every GEMM of t's chains: visit(flops, R block of the stage-1 GEMM that writes the U slot or −1,
// L block of a stage-2 GEMM or, for a stage-1 GEMM, the first L block that reads its U slot or −1).
// Stage 2 runs once per U slot, as in the expander. A part unit's stage 1 skips the Ψ blocks no L
// block reads, as the expander does for HTerm::part.
template <class Visit>
void U1TermCost::walk(const HTerm& t, bool part, Visit&& visit) const {
    if (t.coeff == 0.0)
        return;
    std::vector<std::array<int, 2>> io1, io2;
    transitions(t.D1, t.hc, io1);
    transitions(t.D2, t.hc, io2);
    ByInput rin, lin;
    if (t.R)
        rin.build(*t.R, t.hc, nR_);
    if (t.L)
        lin.build(*t.L, t.hc, nL_);
    const bool filter = part && t.L && t.R;
    std::vector<std::array<int, 4>> slots; // (l sector, r' sector, order, producing R block)
    for (const auto& a : io1)
        for (const auto& b : io2) {
            slots.clear();
            for (const auto& lr : cohort_[static_cast<std::size_t>(dot_pair(a[0], b[0]))]) {
                const int li = lr[0], rj = lr[1];
                const int l0 = t.L ? lin.start[static_cast<std::size_t>(li)] : 0;
                const int l1 = t.L ? lin.start[static_cast<std::size_t>(li) + 1] : 0;
                if (filter && l0 == l1)
                    continue;
                if (!t.R) {
                    slots.push_back({li, rj, static_cast<int>(slots.size()), -1});
                    continue;
                }
                const double dl = Ls_[static_cast<std::size_t>(li)].len, drj = Rs_[static_cast<std::size_t>(rj)].len;
                const int lfirst = l0 < l1 ? lin.items[static_cast<std::size_t>(l0)][0] : -1;
                for (int k = rin.start[static_cast<std::size_t>(rj)]; k < rin.start[static_cast<std::size_t>(rj) + 1];
                     ++k) {
                    const auto& it = rin.items[static_cast<std::size_t>(k)];
                    visit(2.0 * dl * Rs_[static_cast<std::size_t>(it[1])].len * drj, it[0], lfirst);
                    slots.push_back({li, it[1], static_cast<int>(slots.size()), it[0]});
                }
            }
            if (!t.L)
                continue;
            std::sort(slots.begin(), slots.end());
            for (std::size_t k = 0; k < slots.size(); ++k) {
                if (k > 0 && slots[k][0] == slots[k - 1][0] && slots[k][1] == slots[k - 1][1])
                    continue; // one stage-2 pass per U slot, credited to its first stage-1 GEMM
                const int li = slots[k][0];
                const double dl = Ls_[static_cast<std::size_t>(li)].len,
                             dr = Rs_[static_cast<std::size_t>(slots[k][1])].len;
                for (int j = lin.start[static_cast<std::size_t>(li)]; j < lin.start[static_cast<std::size_t>(li) + 1];
                     ++j) {
                    const auto& it = lin.items[static_cast<std::size_t>(j)];
                    visit(2.0 * Ls_[static_cast<std::size_t>(it[1])].len * dl * dr, slots[k][3], it[0]);
                }
            }
        }
}

double U1TermCost::flops(const HTerm& t) const {
    double f = 0.0;
    walk(t, t.part, [&](double x, int, int) { f += x; });
    return f;
}

void U1TermCost::s_rows(const HTerm& t, bool s_left, std::vector<double>& rows) const {
    const BlockSparseOp* S = s_left ? t.L : t.R;
    if (!S)
        return;
    walk(t, true, [&](double x, int ro, int lo) {
        const int o = s_left ? lo : ro;
        if (o >= 0)
            rows[static_cast<std::size_t>(S->bra[static_cast<std::size_t>(o)])] += x;
    });
}

} // namespace compop
