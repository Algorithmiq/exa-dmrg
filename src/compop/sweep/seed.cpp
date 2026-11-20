// The dense eigenvector selections behind a kept basis: the warm-up's seed from a block
// Hamiltonian and the decimation's dense reference.
#include <algorithm>
#include <cmath>
#include <map>
#include <tuple>
#include <utility>
#include <vector>

#include "compop/core/linalg.hpp"
#include "compop/core/matrix.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/sweep/driver.hpp"
#include "compop/sweep/solver_internal.hpp"

namespace compop {

// Sector-resolved eigenvector selection. A is symmetric and block-diagonal in the (N,2Sz) sectors
// of `qn` (a density matrix ΨΨᵀ/ΨᵀΨ, or a block Hamiltonian). Each sector is diagonalized
// separately and the M extreme eigenvectors across all sectors are kept (largest weight for a
// density matrix, lowest energy for H). Each kept column then lives entirely in one sector, so the
// renormalized states carry a definite quantum number, which the block-sparse matvec needs:
// diagonalizing the full A instead would let LAPACK mix cross-sector-degenerate eigenvectors (the
// ±Sz sectors of a spin-symmetric ρ) and corrupt the labels and the routing.
DenseMatrix sector_vecs(const DenseMatrix &A, const std::vector<SZ> &qn, int M, bool lowest) {
    const int n = A.rows();
    // group basis indices by quantum number
    std::vector<SZ> sq;
    std::vector<std::vector<int>> idx;
    for (int i = 0; i < n; ++i) {
        int s = -1;
        for (int k = 0; k < (int)sq.size(); ++k)
            if (sq[k] == qn[i]) {
                s = k;
                break;
            }
        if (s < 0) {
            s = (int)sq.size();
            sq.push_back(qn[i]);
            idx.emplace_back();
        }
        idx[s].push_back(i);
    }
    struct Pick {
        double val;
        int sec, col;
    };
    std::vector<Pick> picks;
    std::vector<DenseMatrix> Vs(sq.size());
    for (int s = 0; s < (int)sq.size(); ++s) {
        const auto &id = idx[s];
        const int d = (int)id.size();
        DenseMatrix sub(d, d, 0.0);
        for (int a = 0; a < d; ++a)
            for (int b = 0; b < d; ++b)
                sub(a, b) = A(id[a], id[b]);
        std::vector<double> w;
        eigh(sub, w, &Vs[s]); // ascending
        for (int k = 0; k < d; ++k)
            picks.push_back({w[k], s, k});
    }
    std::sort(picks.begin(), picks.end(), [&](const Pick &a, const Pick &b) {
        return lowest ? a.val < b.val : a.val > b.val;
    });
    const int keep = std::min(M, n);
    // Group the kept states by sector (stable) so the renormalized basis is
    // sector-contiguous. The kept set is unchanged (same M extreme eigenvectors)
    // — this is a basis permutation (energies invariant) that lets the dot-block
    // matvec use contiguous sector sub-blocks (no gather/scatter).
    std::stable_sort(picks.begin(), picks.begin() + keep, [](const Pick &a, const Pick &b) { return a.sec < b.sec; });
    DenseMatrix C(n, keep, 0.0);
    for (int c = 0; c < keep; ++c) {
        const Pick &p = picks[c];
        const auto &id = idx[p.sec];
        for (int a = 0; a < (int)id.size(); ++a)
            C(id[a], c) = Vs[p.sec](a, p.col);
    }
    return C;
}

// Warm-up truncation: no wavefunction yet, so the low-energy eigenstates of the block Hamiltonian are
// kept. The M globally lowest states sit near the block's own energy minimum (about half filling),
// which overshoots the target particle number for systems below half filling, and the target
// (N,2Sz) sector of the superblock then becomes unreachable. The standard warm-up shifts by a
// chemical potential: the M lowest of (E − μ·N) with μ ≈ dE_min/dN at the proportional block
// filling n_target, whose minimum sits at n_target; applied at every warm-up step, it keeps the
// whole grown chain proportional.
DenseMatrix lowest_h_eigvecs(const SymmetryRules &rules,
                             const DenseMatrix &H,
                             int M,
                             const std::vector<SZ> &qn,
                             int n_target,
                             int two_s_cap) {
    const int n = H.rows();
    // Lossless steps (n ≤ M) run through the same path with keep = n: the result
    // is the full sector-pure block-H eigenbasis — a real isometry, not the empty
    // "lossless marker" BlockC. The marker would make predict_forward/backward bail
    // out ("caller falls back"), so a run whose warm-up is entirely lossless would
    // have no White transport in its first sweep: every bond would solve from a
    // random start, and the Davidson can lock onto an excited state that the
    // following sweeps then reproduce self-consistently — the retained MPS (what
    // the measurements see) then disagrees with the reported best-bond energy.

    std::vector<SZ> sq;
    std::vector<std::vector<int>> idx;
    for (int i = 0; i < n; ++i) {
        int s = -1;
        for (int k = 0; k < (int)sq.size(); ++k)
            if (sq[k] == qn[i]) {
                s = k;
                break;
            }
        if (s < 0) {
            s = (int)sq.size();
            sq.push_back(qn[i]);
            idx.emplace_back();
        }
        idx[s].push_back(i);
    }
    struct Pick {
        double val;
        int sec, col;
    };
    std::vector<Pick> picks;
    std::vector<DenseMatrix> Vs(sq.size());
    std::map<int, double> emin; // lowest block-H eigenvalue per particle number N
    for (int s = 0; s < (int)sq.size(); ++s) {
        const auto &id = idx[s];
        const int d = (int)id.size();
        DenseMatrix sub(d, d, 0.0);
        for (int a = 0; a < d; ++a)
            for (int b = 0; b < d; ++b)
                sub(a, b) = H(id[a], id[b]);
        std::vector<double> w;
        eigh(sub, w, &Vs[s]);
        auto it = emin.find(sq[s].n);
        if (it == emin.end() || w[0] < it->second)
            emin[sq[s].n] = w[0];
        for (int k = 0; k < d; ++k)
            picks.push_back({w[k], s, k});
    }
    // μ = central-difference slope of E_min(N) around the N closest to n_target.
    double mu = 0.0;
    const std::vector<std::pair<int, double>> en(emin.begin(),
                                                 emin.end()); // sorted by N
    if (en.size() >= 2) {
        int c = 0;
        for (int i = 1; i < (int)en.size(); ++i)
            if (std::abs(en[i].first - n_target) < std::abs(en[c].first - n_target))
                c = i;
        const int lo = std::max(0, c - 1), hi = std::min((int)en.size() - 1, c + 1);
        if (hi > lo)
            mu = (en[hi].second - en[lo].second) / double(en[hi].first - en[lo].first);
    }
    // Coverage-first selection. A plain global (E − μN) cut collapses the kept
    // particle-number range to a single N sector at low M (even where the lossless
    // block spans several) → the wavefunction cannot represent the ground state's
    // block entanglement → local-minimum trap. Instead fill the basis round-robin
    // over particle numbers N (ordered by |N − n_target|), taking each N's
    // lowest-(E − μN) state in turn, so the kept basis spans the full N-range from
    // the first round. Within an N, states are taken in (E − μN) order (favouring
    // the relevant 2Sz). Sector-complete seed (not noise): legitimate block-H
    // eigenvectors, only selected to preserve the particle-number spread.
    // The round-robin bucket is the particle number; within an N the states compete on energy (the
    // 2Sz sectors of an N in the Abelian labels — the relevant projection wins). In SU(2) mode a
    // multiplet whose spin exceeds two_s_cap is not a candidate at all: a block's lowest multiplets
    // at a given N can be high-spin (an open-shell fragment's Hund's-rule states), and a spin the
    // rest of the chain cannot balance to the target can never enter the wavefunction — keeping it
    // would spend the budget on dead weight and leave the target sector empty at the first bonds.
    auto score = [&](const Pick &p) { return p.val - mu * sq[p.sec].n; };
    auto bucket_of = [&](int sec) { return std::make_pair(sq[sec].n, 0); };
    std::map<std::pair<int, int>, std::vector<int>> byN; // bucket → pick indices, lowest-score first
    for (int i = 0; i < (int)picks.size(); ++i) {
        if (two_s_cap >= 0 && rules.spin_adapted() && sq[picks[i].sec].two_sz > two_s_cap)
            continue;
        byN[bucket_of(picks[i].sec)].push_back(i);
    }
    for (auto &kv : byN)
        std::sort(kv.second.begin(), kv.second.end(), [&](int a, int b) { return score(picks[a]) < score(picks[b]); });
    // SU(2): within an N the spins take turns — round r of the list holds the r-th lowest
    // multiplet of every S (S ascending), so a fragment whose lowest multiplets are all high-spin
    // still seeds the low spins the target needs, at every N and at every step of the chain (the
    // cap above only removes the spins that could never couple). The Abelian order is untouched.
    if (rules.spin_adapted())
        for (auto &kv : byN) {
            std::vector<int> &lst = kv.second;
            std::map<int, int> seen;                      // 2S → how many of that spin placed so far (= the round)
            std::vector<std::tuple<int, int, int>> keyed; // (round, 2S, original position)
            for (int pos = 0; pos < (int)lst.size(); ++pos) {
                const int two_s = sq[picks[lst[pos]].sec].two_sz;
                keyed.emplace_back(seen[two_s]++, two_s, pos);
            }
            std::sort(keyed.begin(), keyed.end());
            std::vector<int> re;
            re.reserve(lst.size());
            for (const auto &k : keyed)
                re.push_back(lst[std::get<2>(k)]);
            lst.swap(re);
        }
    std::vector<std::pair<int, int>> Norder; // buckets ordered by relevance |N − n_target|
    for (const auto &kv : byN)
        Norder.push_back(kv.first);
    std::sort(Norder.begin(), Norder.end(), [&](const std::pair<int, int> &a, const std::pair<int, int> &b) {
        const int da = std::abs(a.first - n_target), db = std::abs(b.first - n_target);
        if (da != db)
            return da < db;
        return a != b ? a < b : false;
    });
    const int keep = std::min(M, n);
    std::vector<int> chosen; // pick indices, round-robin over the buckets
    chosen.reserve(keep);
    std::map<std::pair<int, int>, int> cursor; // next unused index per bucket
    while ((int)chosen.size() < keep) {
        bool any = false;
        for (const std::pair<int, int> &N : Norder) {
            if ((int)chosen.size() >= keep)
                break;
            const std::vector<int> &lst = byN[N];
            int &c = cursor[N];
            if (c < (int)lst.size()) {
                chosen.push_back(lst[c++]);
                any = true;
            }
        }
        if (!any)
            break; // all N exhausted (keep ≤ n, so this only trips at full coverage)
    }
    std::stable_sort(chosen.begin(),
                     chosen.end(), // sector-contiguous kept basis
                     [&](int a, int b) { return picks[a].sec < picks[b].sec; });
    DenseMatrix C(n, (int)chosen.size(), 0.0);
    for (int c = 0; c < (int)chosen.size(); ++c) {
        const Pick &p = picks[chosen[c]];
        const auto &id = idx[p.sec];
        for (int a = 0; a < (int)id.size(); ++a)
            C(id[a], c) = Vs[p.sec](a, p.col);
    }
    return C;
}

} // namespace compop
