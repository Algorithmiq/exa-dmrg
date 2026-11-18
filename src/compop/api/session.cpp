// Session — see session.hpp. compute() delegates to the sweep driver with the keep hook.
// Measurements run as a MEASUREMENT SWEEP: one extra frozen resume sweep ending forward. No bond is
// solved; the retained Ψ is carried across the bonds by the sweep's decimation and prediction, and
// every requested pass measures it against the live blocks through the driver's MeasureHook — bases
// consistent per bond (integer 1-RDM traces, E_rec residuals at the canonical-MPS level). The
// retained state is the one this sweep leaves behind. The chain edges (the un-truncated single-site
// init blocks) use trivial identity isometries.
#include "compop/api/session.hpp"

#include "compop/core/coupled.hpp"    // dot_pair / n_dot_states — the centre-site index space
#include "compop/sweep/sweep_su2.hpp" // session_is_su2 — the retained state's symmetry

#include <algorithm>
#include "compop/util/rssmark.hpp" // RssPhase — names the post-sweep completions for the crash report

#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "compop/backend/device.hpp"
#include "compop/comm/gpu_layout.hpp" // kGpuDeviceAuto — the device the engine chooses
#include "compop/comm/mpi.hpp"
#include "compop/core/blocksparse.hpp" // kSiteQN — the trivial edge-isometry quantum numbers
#include "compop/store/serialize.hpp"  // write_blockc/read_blockc — the block-sparse isometry save

namespace compop {

namespace {
// Run `checks`; throw on every rank if they failed on any. The failing rank rethrows its own.
template <class Checks>
void agree_on(Checks&& checks) {
    std::exception_ptr local;
    try {
        checks();
    }
    catch (...) {
        local = std::current_exception();
    }
    int bad = local ? 1 : 0;
    compop_allreduce_max(bad);
    if (local)
        std::rethrow_exception(local);
    if (bad)
        throw std::runtime_error("Session: the call was rejected on another rank, see its error");
}

// Make rank 0's integrals every rank's. Each rank derives its own, and those differ in the last
// bits under threaded integral transforms, or by more when ranks disagree about the orbitals. The
// active space and the target are checked to agree first. Collective; nothing at one rank.
void share_integrals(FCIDUMP& fd, int n_elec, int two_sz) {
    if (compop_mpi().size <= 1)
        return;
    struct Shape {
        long long norb, uhf, n_elec, two_sz, h1a, h1b, h2aa, h2ab, h2bb;
    };
    const Shape mine{fd.norb,
                     fd.uhf ? 1 : 0,
                     n_elec,
                     two_sz,
                     static_cast<long long>(fd.h1e.size()),
                     static_cast<long long>(fd.h1b.size()),
                     static_cast<long long>(fd.h2e.size()),
                     static_cast<long long>(fd.h2ab.size()),
                     static_cast<long long>(fd.h2bb.size())};
    Shape root = mine;
    compop_bcast_bytes(&root, sizeof root);
    agree_on([&] {
        if (std::memcmp(&mine, &root, sizeof mine) == 0)
            return;
        const auto show = [](const Shape& x) {
            return "norb " + std::to_string(x.norb) + (x.uhf ? " unrestricted" : " restricted") + ", n_elec "
                   + std::to_string(x.n_elec) + ", two_sz " + std::to_string(x.two_sz) + ", integral sizes "
                   + std::to_string(x.h1a) + "/" + std::to_string(x.h1b) + "/" + std::to_string(x.h2aa) + "/"
                   + std::to_string(x.h2ab) + "/" + std::to_string(x.h2bb);
        };
        throw std::invalid_argument("MPI rank " + std::to_string(compop_mpi().rank)
                                    + " disagrees with rank 0 about the active space (" + show(mine) + " here, "
                                    + show(root)
                                    + " on rank 0). The ranks are not solving the same active space, which the "
                                      "integral broadcast cannot fix — check that every rank builds the same CAS.");
    });
    for (std::vector<double>* v : {&fd.h1e, &fd.h1b, &fd.h2e, &fd.h2ab, &fd.h2bb})
        if (!v->empty())
            compop_bcast_bytes(v->data(), v->size() * sizeof(double));
    compop_bcast_double(fd.ecore);
}

// Make rank 0's reordering options every rank's: they decide whether a probe solve runs.
void share_reorder(ReorderOptions& r, SymMode& sym) {
    if (compop_mpi().size <= 1)
        return;
    struct Pod {
        ReorderMode mode;
        SymMode sym;
        int probe_bond, probe_sweeps;
        double probe_e_conv;
        long long n;
    } p{r.mode, sym, r.probe_bond, r.probe_sweeps, r.probe_e_conv, static_cast<long long>(r.order.size())};
    compop_bcast_bytes(&p, sizeof p);
    r.mode = p.mode;
    sym = p.sym;
    r.probe_bond = p.probe_bond;
    r.probe_sweeps = p.probe_sweeps;
    r.probe_e_conv = p.probe_e_conv;
    r.order.resize(static_cast<std::size_t>(p.n));
    if (p.n)
        compop_bcast_bytes(r.order.data(), r.order.size() * sizeof(int));
}
} // namespace

Session::Session(FCIDUMP fd, int n_elec, int two_sz, RunOptions opts)
    : fd_(std::move(fd)),
      opts_(std::move(opts)),
      n_elec_(n_elec),
      two_sz_(two_sz),
      dw_(std::numeric_limits<double>::quiet_NaN()) {
    compop_mpi_set(opts_.comm_f);
    share_integrals(fd_, n_elec_, two_sz_);
    share_reorder(opts_.reorder, opts_.sym);
    init_order_();
}

Session::Session(FCIDUMP fd, int n_elec, int two_sz, RunOptions opts, Shared)
    : fd_(std::move(fd)),
      opts_(std::move(opts)),
      n_elec_(n_elec),
      two_sz_(two_sz),
      dw_(std::numeric_limits<double>::quiet_NaN()) {
    compop_mpi_set(opts_.comm_f);
    init_order_();
}

void Session::init_order_() {
    opts_.site_order.clear();
    order_.clear();
    order_fixed_ = true;
    // The options are rank 0's on every rank, so these throw on every rank alike.
    const ReorderOptions& r = opts_.reorder;
    const bool root = compop_mpi().rank == 0;
    if (r.mode == ReorderMode::FiedlerMi && opts_.sym == SymMode::SU2)
        throw std::invalid_argument("Session: reorder='fiedler-mi' needs the two-orbital mutual information, "
                                    "which the SU(2) mode does not have; use 'fiedler' or an explicit order");
    if (r.mode == ReorderMode::FiedlerMi && (r.probe_sweeps < 1 || r.probe_bond < 0))
        throw std::invalid_argument("Session: the reorder probe needs probe_sweeps >= 1 and probe_bond >= 0");
    switch (r.mode) {
        case ReorderMode::Off:
            break;
        case ReorderMode::Explicit:
            set_order_(r.order);
            break;
        case ReorderMode::Fiedler:
            set_order_(root ? fiedler_order(exchange_interaction_matrix(fd_), fd_.norb) : std::vector<int>());
            break;
        case ReorderMode::FiedlerMi:
            order_fixed_ = false;
            break;
    }
}

void Session::set_order_(std::vector<int> order) {
    long long n = static_cast<long long>(order.size());
    compop_bcast_bytes(&n, sizeof n);
    order.resize(static_cast<std::size_t>(n));
    if (n)
        compop_bcast_bytes(order.data(), order.size() * sizeof(int));
    check_order(order, fd_.norb); // rank 0's order, so every rank throws alike
    permute_orbitals(fd_, order);
    order_ = std::move(order);
    opts_.site_order = order_;
    order_fixed_ = true;
}

std::vector<int> Session::site_map_() const {
    if (!order_.empty())
        return order_;
    std::vector<int> id(static_cast<std::size_t>(fd_.norb));
    for (int k = 0; k < fd_.norb; ++k)
        id[static_cast<std::size_t>(k)] = k;
    return id;
}

const std::vector<int>& Session::order() const {
    if (!order_fixed_)
        throw std::runtime_error("Session: the 'fiedler-mi' order is chosen by the first solve or resolve_order()");
    return order_;
}

void Session::resolve_order(int max_bond, int warmup_bond, std::vector<double> noise) {
    if (order_fixed_)
        return;
    agree_on([&] {
        if (max_bond < 1)
            throw std::invalid_argument("Session: resolve_order needs max_bond >= 1");
    });
    cleanup();
    const ReorderOptions r = opts_.reorder;
    const int bond = reorder_probe_bond(r, max_bond);
    RunOptions po = opts_;
    po.reorder = ReorderOptions();
    po.site_order.clear();
    po.checkpoint_dir.clear();
    if (compop_mpi().rank == 0 && opts_.profiling >= 1)
        std::fprintf(stderr, "[compop] reorder: probe solve at max_bond = %d for the mutual information\n", bond);
    std::vector<double> mi;
    {
        // The probe borrows the integrals, which are still in the caller's order, and hands them back.
        Session probe(std::move(fd_), n_elec_, two_sz_, std::move(po), Shared{});
        struct GiveBack {
            FCIDUMP& to;
            FCIDUMP& from;
            ~GiveBack() { to = std::move(from); }
        } give_back{fd_, probe.fd_};
        probe.compute(bond, r.probe_sweeps, warmup_bond, r.probe_e_conv, std::move(noise));
        mi = probe.mutual_information(false);
        probe.cleanup();
    }
    set_order_(compop_mpi().rank == 0 ? fiedler_order(mi, fd_.norb) : std::vector<int>());
}

double Session::compute(int max_bond,
                        int n_sweeps,
                        int warmup_bond,
                        double e_conv,
                        std::vector<double> noise,
                        int e_conv_min_sweeps) {
    cleanup(); // at most ONE retained MPS — drop the previous state (and its scratch) first
    resolve_order(max_bond, warmup_bond, noise);
    RunOptions o = opts_;
    o.warmup_bond = warmup_bond;
    o.e_conv = e_conv;
    o.e_conv_min_sweeps = e_conv_min_sweeps;
    o.noise = std::move(noise);
    const double e = run_dmrg(fd_, n_elec_, two_sz_, max_bond, n_sweeps, o, &st_);
    dw_ = compop_last_dw(); // the final sweep's max — pairs with `e` for extrapolation
    sweeps_done_ = compop_last_sweeps();
    converged_ = compop_last_converged();
    return e;
}

double Session::project(int max_bond, int n_sweeps, double e_conv, std::vector<double> noise, int e_conv_min_sweeps) {
    agree_on([&] {
        if (!st_.valid() || st_.psi0.empty())
            throw std::runtime_error("Session: no retained MPS — call compute() first");
        if (n_sweeps < 1)
            throw std::runtime_error("Session: project needs n_sweeps >= 1");
    });
    measured_ = false; // the projected state replaces the measured one
    meas_ = Measurements();
    rdm_done_ = false;
    rdm_ = RdmResults();
    mi_done_ = false;
    mi_s2_.clear();
    RunOptions o = opts_;
    o.e_conv = e_conv;
    o.e_conv_min_sweeps = e_conv_min_sweeps;
    o.noise = std::move(noise);
    // st_ holds a valid state → run_dmrg RESUMES from it (skips the warm-up, starts in the
    // direction the retained state ended on, re-decimates to the new max_bond) and re-retains.
    const double e = run_dmrg(fd_, n_elec_, two_sz_, max_bond, n_sweeps, o, &st_);
    dw_ = compop_last_dw();
    sweeps_done_ = compop_last_sweeps();
    converged_ = compop_last_converged();
    return e;
}

double Session::restart(FCIDUMP fd,
                        int max_bond,
                        int n_sweeps,
                        double e_conv,
                        std::vector<double> noise,
                        int e_conv_min_sweeps) {
    agree_on([&] {
        if (!st_.valid())
            throw std::runtime_error("Session: no retained MPS — call compute() first");
        if (n_sweeps < 1)
            throw std::runtime_error("Session: restart needs n_sweeps >= 1");
        // The isometries are indexed by site, so a different orbital count cannot describe the
        // same state. Reject rather than let the driver's per-site dimension check report it as a
        // corrupt trial start — the caller passed the wrong active space, and saying so is more
        // useful.
        if (fd.norb != st_.K)
            throw std::runtime_error("Session: restart integrals span " + std::to_string(fd.norb)
                                     + " orbitals, the retained MPS " + std::to_string(st_.K));
        if (fd.uhf != fd_.uhf)
            throw std::runtime_error("Session: restart cannot switch between restricted and unrestricted integrals");
    });
    share_integrals(fd, n_elec_, two_sz_);
    if (!order_.empty())
        permute_orbitals(fd, order_);
    // The retained observables describe the OLD Hamiltonian's state — drop them before the state
    // they belong to disappears, exactly as project() does.
    measured_ = false;
    meas_ = Measurements();
    rdm_done_ = false;
    rdm_ = RdmResults();
    mi_done_ = false;
    mi_s2_.clear();
    fd_ = std::move(fd);
    RunOptions o = opts_;
    o.e_conv = e_conv;
    o.e_conv_min_sweeps = e_conv_min_sweeps;
    o.noise = std::move(noise);
    // isometries_only makes the driver TRIAL START: it runs the warm-up (the blocks must be rebuilt
    // for the new integrals) but takes each isometry from the retained state instead of deriving
    // it from this Hamiltonian's block-H eigenbasis. See the `trial start` flag in driver.cpp.
    st_.isometries_only = true;
    const double e = run_dmrg(fd_, n_elec_, two_sz_, max_bond, n_sweeps, o, &st_);
    dw_ = compop_last_dw();
    sweeps_done_ = compop_last_sweeps();
    converged_ = compop_last_converged();
    return e;
}

namespace {
// Expand a sector list back to the per-index QN vector — the inverse of sector_ranges(). The
// ranges tile [0, dim) exactly (maximal equal-QN runs of a sector-ordered basis), so every entry
// is written.
std::vector<SZ> expand_secs(const std::vector<SecRange>& secs, int dim) {
    std::vector<SZ> qn(static_cast<std::size_t>(dim));
    for (const SecRange& s : secs)
        for (int i = 0; i < s.len; ++i)
            qn[static_cast<std::size_t>(s.start + i)] = s.q;
    return qn;
}
// std::to_string prints 6 decimals, so every violation near a 1e-10 tolerance would read
// "0.000000". Error messages exist to be acted on.
std::string sci(double v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.3e", v);
    return buf;
}
} // namespace

std::vector<MpsSite> Session::export_isometries() const {
    // MpsSite is the Abelian exchange form: 4·blockDim rows in the four-dot-state order, labels
    // (N, 2Sz). A spin-adapted chain has three dot multiplets and (N, 2S) sectors — a different
    // contract, not a relabelling of this one.
    if (session_is_su2(st_))
        throw std::runtime_error("Session: export_isometries is not available in SU(2) mode yet");
    if (!st_.valid())
        throw std::runtime_error("Session: no retained MPS — call compute() first");
    std::vector<MpsSite> iso;
    for (int k = 1; k <= st_.K - 2; ++k) {
        const BlockC bc = st_.use_ooc ? st_.pager->load_blockc("Ce", k) : st_.CenvBc[static_cast<std::size_t>(k)];
        if (bc.empty() || bc.sysSide)
            throw std::runtime_error("Session: export_isometries has no env isometry at site " + std::to_string(k));
        MpsSite s;
        s.site = k;
        s.c = bc.to_dense();
        s.block_qn = expand_secs(bc.blockSecs, bc.blockDim);
        s.kept_qn = expand_secs(bc.keptSecs, bc.keptDim);
        iso.push_back(std::move(s));
    }
    return iso;
}

MpsState Session::export_state() {
    // MpsState is the Abelian form (see export_isometries).
    if (session_is_su2(st_))
        throw std::runtime_error("Session: export_state is not available in SU(2) mode yet");
    if (!st_.valid() || st_.psi0.empty())
        throw std::runtime_error("Session: no retained MPS — call compute() first");
    const int K = st_.K;
    const int b = st_.psi_bond;
    if (K < 4)
        throw std::runtime_error("Session: export_state needs at least 4 orbitals, got " + std::to_string(K));
    // The centre has to sit at a chain end, or the side this does not export holds stale
    // isometries rather than none, and what comes back is a projection of the state, not the state.
    if (b != (st_.psi_fwd ? K - 2 : 0))
        throw std::runtime_error("Session: export_state expects the retained centre at bond "
                                 + std::to_string(st_.psi_fwd ? K - 2 : 0) + " after a "
                                 + (st_.psi_fwd ? "forward" : "backward") + " half, found bond " + std::to_string(b));

    MpsState out;
    out.norb = K;
    out.center_bond = b;
    out.sys_fresh = st_.psi_fwd;
    out.target = SZ(st_.n_elec, st_.two_sz);
    out.order = order_;

    const bool want_sys = st_.psi_fwd;
    const char* tag = want_sys ? "Cs" : "Ce";
    auto load = [&](int j) -> BlockC {
        if (st_.use_ooc)
            return st_.pager->load_blockc(tag, j);
        const std::vector<BlockC>& v = want_sys ? st_.CsysBc : st_.CenvBc;
        return v[static_cast<std::size_t>(j)];
    };
    // sys: C[j] maps (basis of 0..j-1) ⊗ orbital j onto the basis of 0..j, so the state needs
    // j = 1..b-1 (j = 0 is the edge identity). env: k = b+2..K-2, mirrored.
    const int first = want_sys ? 1 : b + 2;
    const int last = want_sys ? b - 1 : K - 2;
    for (int j = first; j <= last; ++j) {
        const BlockC bc = load(j);
        if (bc.empty() || bc.sysSide != want_sys)
            throw std::runtime_error(std::string("Session: export_state has no ") + (want_sys ? "sys" : "env")
                                     + " isometry at site " + std::to_string(j));
        MpsSite s;
        s.site = j;
        s.c = bc.to_dense();
        s.block_qn = expand_secs(bc.blockSecs, bc.blockDim);
        s.kept_qn = expand_secs(bc.keptSecs, bc.keptDim);
        out.isometries.push_back(std::move(s));
    }
    // The bases Ψ couples: the vacuum on the side with no orbitals, and on the other the kept
    // basis of the isometry next to the centre, which is that block's basis. So no operator block
    // is loaded for it.
    const std::vector<SZ>& inner = want_sys ? out.isometries.back().kept_qn : out.isometries.front().kept_qn;
    out.l_qn = want_sys ? inner : st_.vac.qn;
    out.r_qn = want_sys ? st_.vac.qn : inner;
    out.psi = st_.psi0.to_dense(4 * static_cast<int>(out.l_qn.size()), 4 * static_cast<int>(out.r_qn.size()));
    return out;
}

MpsChain Session::chain() const {
    // The overlap reads the Abelian form (see export_isometries).
    if (session_is_su2(st_))
        throw std::runtime_error("Session: overlap is not available in SU(2) mode yet");
    if (!st_.valid() || st_.psi0.empty())
        throw std::runtime_error("Session: no retained MPS — call compute() first");
    const int K = st_.K;
    if (K < 4)
        throw std::runtime_error("Session: overlap needs at least 4 orbitals, got " + std::to_string(K));
    // As in export_state(): away from a chain end the other side holds stale isometries.
    if (st_.psi_bond != (st_.psi_fwd ? K - 2 : 0))
        throw std::runtime_error("Session: overlap expects the retained centre at bond "
                                 + std::to_string(st_.psi_fwd ? K - 2 : 0) + ", found bond "
                                 + std::to_string(st_.psi_bond));
    const SessionState* st = &st_;
    const bool sys = st_.psi_fwd;
    auto iso = [st, sys](int k) -> std::shared_ptr<const BlockC> {
        if (st->use_ooc)
            return std::make_shared<const BlockC>(st->pager->load_blockc(sys ? "Cs" : "Ce", k));
        const std::vector<BlockC>& v = sys ? st->CsysBc : st->CenvBc;
        if (k < 0 || k >= static_cast<int>(v.size()))
            return nullptr;
        return std::shared_ptr<const BlockC>(std::shared_ptr<const BlockC>(), &v[static_cast<std::size_t>(k)]);
    };
    return MpsChain(K, SZ(st_.n_elec, st_.two_sz), sys, &st_.psi0, iso);
}

double Session::overlap(const MpsChain& a, const MpsChain& b, int gpu) const {
    const bool use_gpu = gpu < 0 ? opts_.gpu : gpu != 0;
    // The device the run would pick, for a session that has not run yet (see run_dmrg).
    const int device = opts_.gpu_device == kGpuDeviceAuto ? compop_local_gpu_device() : opts_.gpu_device;
    if (use_gpu && device >= 0)
        gpu_set_device(device);
    return mps_overlap(a, b, use_gpu);
}

namespace {
// Each site's BlockC from trial isometries, checked. Throws on the first violation.
std::vector<BlockC> trial_env(const std::vector<MpsSite>& iso, int K, double tol) {
    const auto bad = [](const std::string& m) { throw std::runtime_error("Session: " + m); };
    std::vector<SZ> edge_qn;
    for (int a = 0; a < n_dot_states(); ++a)
        edge_qn.push_back(dot_qn(a));
    std::vector<BlockC> env(static_cast<std::size_t>(K));
    for (int k = 1; k <= K - 2; ++k) {
        const MpsSite& s = iso[static_cast<std::size_t>(k - 1)];
        const std::string at = "trial_mps site " + std::to_string(k) + ": ";
        const int bd = static_cast<int>(s.block_qn.size()), kd = static_cast<int>(s.kept_qn.size());
        if (kd == 0 || bd == 0)
            bad(at + "empty basis (blockDim/keptDim must be > 0)");
        if (s.c.rows() != 4 * bd || s.c.cols() != kd)
            bad(at + "C is " + std::to_string(s.c.rows()) + "x" + std::to_string(s.c.cols()) + ", expected "
                + std::to_string(4 * bd) + "x" + std::to_string(kd) + " (4*|block_qn| x |kept_qn|)");
        if (kd > 4 * bd)
            bad(at + "keeps more states than the grown basis has");
        // The two names of one basis must agree: site k's block basis IS site k+1's kept basis,
        // and they terminate on init_renorm_block, whose basis is exactly kSiteQN. A
        // dimension-only check (what the driver does) passes on two different bases of equal size.
        const std::vector<SZ>& below = (k == K - 2) ? edge_qn : iso[static_cast<std::size_t>(k)].kept_qn;
        if (s.block_qn != below)
            bad(at
                + (k == K - 2 ? "block basis is not the 4-state site basis they terminate on"
                              : "block basis disagrees with site " + std::to_string(k + 1) + "'s kept basis"));
        // Sector-ORDERED: each distinct QN one contiguous run. sector_ranges() groups maximal
        // runs, so an interleaved basis becomes duplicate sectors — structurally valid, wrong.
        for (int m = 1; m < kd; ++m)
            if (!(s.kept_qn[static_cast<std::size_t>(m)] == s.kept_qn[static_cast<std::size_t>(m - 1)]))
                for (int p = 0; p < m - 1; ++p)
                    if (s.kept_qn[static_cast<std::size_t>(p)] == s.kept_qn[static_cast<std::size_t>(m)])
                        bad(at + "kept basis is not sector-ordered (sector of state " + std::to_string(m)
                            + " reappears after an interruption)");
        // Sector purity, and with it the validity of blockc_from_dense's dominant-row inference:
        // all of column m's weight must sit on rows whose QN is kept_qn[m].
        const DotLayout lay{n_dot_states(), bd, /*sysSide=*/false};
        for (int a = 0; a < n_dot_states(); ++a)
            for (int r = 0; r < bd; ++r) {
                const SZ q = dot_qn(a) + s.block_qn[static_cast<std::size_t>(r)];
                for (int m = 0; m < kd; ++m) {
                    if (q == s.kept_qn[static_cast<std::size_t>(m)])
                        continue;
                    const double v = s.c(lay.flat(r, a), m);
                    if (std::fabs(v) > tol)
                        bad(at + "kept state " + std::to_string(m) + " is labelled "
                            + s.kept_qn[static_cast<std::size_t>(m)].str() + " but carries weight " + sci(v)
                            + " in sector " + q.str());
                }
            }
        // CᵀC = 1, evaluated PER SECTOR. Two reasons, and the second is the real one:
        //  • cost. The flat triple loop is O(keptDim² · 4·blockDim), which is nothing on a test
        //    cell and minutes of pure validation on a CI start with thousands of kept states.
        //    Per sector it is Σ_s (rows in s)·(states in s)², smaller by the sector count squared.
        //  • correctness of the question. to_blocksparse selects blocks by quantum number, so the
        //    off-sector weight tolerated above never reaches the stored operator. The per-sector
        //    Gram is the orthonormality of what the engine will ACTUALLY build; the flat one would
        //    fold in a cross-sector overlap that gets discarded.
        // The diagonal is still checked for every column, which is what rejects a zero column —
        // the case where the dominant-row rule would pick row 0 and label it arbitrarily.
        {
            const std::vector<SecRange> ksec = sector_ranges(s.kept_qn);
            std::vector<double> g;
            for (const SecRange& sec : ksec) {
                g.assign(static_cast<std::size_t>(sec.len) * sec.len, 0.0);
                for (int a = 0; a < n_dot_states(); ++a)
                    for (int r = 0; r < bd; ++r) {
                        if (!(dot_qn(a) + s.block_qn[static_cast<std::size_t>(r)] == sec.q))
                            continue;
                        const int row = lay.flat(r, a);
                        for (int m = 0; m < sec.len; ++m) {
                            const double v = s.c(row, sec.start + m);
                            if (v == 0.0)
                                continue;
                            for (int n = m; n < sec.len; ++n)
                                g[static_cast<std::size_t>(m) * sec.len + n] += v * s.c(row, sec.start + n);
                        }
                    }
                for (int m = 0; m < sec.len; ++m)
                    for (int n = m; n < sec.len; ++n) {
                        const double ov = g[static_cast<std::size_t>(m) * sec.len + n];
                        if (std::fabs(ov - (m == n ? 1.0 : 0.0)) > tol)
                            bad(at + "C is not orthonormal: <" + std::to_string(sec.start + m) + "|"
                                + std::to_string(sec.start + n) + "> = " + sci(ov));
                    }
            }
        }
        // Row QN of the dot-extended basis, in the env flat order.
        std::vector<SZ> qn(static_cast<std::size_t>(lay.dim()));
        for (int a = 0; a < n_dot_states(); ++a)
            for (int r = 0; r < bd; ++r)
                qn[static_cast<std::size_t>(lay.flat(r, a))] = dot_qn(a) + s.block_qn[static_cast<std::size_t>(r)];
        env[static_cast<std::size_t>(k)] = blockc_from_dense(s.c, qn, bd, /*sysSide=*/false);
    }
    return env;
}
} // namespace

double Session::trial_mps(const std::vector<MpsSite>& iso,
                          int max_bond,
                          int n_sweeps,
                          double e_conv,
                          double tol,
                          std::vector<double> noise) {
    // The isometries use the Abelian convention (see export_isometries).
    if (opts_.sym == SymMode::SU2)
        throw std::runtime_error("Session: trial_mps is not available in SU(2) mode yet");
    const int K = fd_.norb;
    const auto bad = [](const std::string& m) { throw std::runtime_error("Session: " + m); };
    agree_on([&] {
        if (n_sweeps < 1)
            throw std::runtime_error("Session: trial_mps needs n_sweeps >= 1");
        if (!order_fixed_)
            throw std::runtime_error("Session: trial_mps: the 'fiedler-mi' order is not chosen yet — call "
                                     "resolve_order() and build the trial in order()");
        // Sites 1..K-2, each exactly once, ascending — the order the warm-up consumes them in, so
        // an out-of-order set is a caller mistake worth naming rather than sorting away.
        const int want = std::max(0, K - 2);
        if (static_cast<int>(iso.size()) != want)
            bad("trial_mps expects " + std::to_string(want) + " sites (1.." + std::to_string(K - 2) + ") for "
                + std::to_string(K) + " orbitals, got " + std::to_string(iso.size()));
        for (int i = 0; i < want; ++i)
            if (iso[static_cast<std::size_t>(i)].site != i + 1)
                bad("trial_mps site " + std::to_string(i) + " is labelled "
                    + std::to_string(iso[static_cast<std::size_t>(i)].site) + ", expected " + std::to_string(i + 1)
                    + " (they must be ascending, sites 1..K-2)");
        // fabs(NaN) > tol is false, so every check below waves a non-finite entry through. It
        // also breaks the checksum compare (NaN != NaN), which would report a rank disagreement
        // that is not one.
        for (const MpsSite& s : iso) {
            const std::vector<double>& d = s.c.data();
            for (std::size_t i = 0; i < d.size(); ++i)
                if (!std::isfinite(d[i]))
                    bad("trial_mps site " + std::to_string(s.site) + ": C element " + std::to_string(i)
                        + " is not finite");
        }
    });
    // Under MPI every rank must pass identical isometries: they fix the renormalized bases, ranks
    // that disagree build different block structures and the per-Davidson-iteration Allreduce then
    // sums partial σ of different operators. Checksum + compare against rank 0 rather than
    // broadcast them — this is a caller bug (each rank converted its own CI vector), and reporting
    // it beats papering over it.
    if (compop_mpi().size > 1) {
        double sum = 0.0;
        for (const MpsSite& s : iso) { // fixed traversal → deterministic summation order
            sum += s.site + 7.0 * s.c.rows() + 13.0 * s.c.cols();
            const std::vector<double>& d = s.c.data();
            for (std::size_t i = 0; i < d.size(); ++i)
                sum += d[i] * static_cast<double>(i % 97 + 1);
            for (const SZ& q : s.block_qn)
                sum += 3.0 * q.n + 5.0 * q.two_sz;
            for (const SZ& q : s.kept_qn)
                sum += 11.0 * q.n + 17.0 * q.two_sz;
        }
        double root = sum;
        compop_bcast_double(root);
        int differs = (sum == root) ? 0 : 1;
        compop_allreduce_max(differs);
        if (differs)
            bad("trial_mps was given different isometries on different ranks");
    }
    // Build (and check) every BlockC BEFORE touching the session: a rejected set must leave a
    // retained MPS intact, so nothing below this can throw.
    std::vector<BlockC> env;
    agree_on([&] { env = trial_env(iso, K, tol); });

    return trial_start_(std::move(env), /*sys=*/false, max_bond, n_sweeps, e_conv, std::move(noise));
}

double Session::trial_start_(std::vector<BlockC> chain,
                             bool sys,
                             int max_bond,
                             int n_sweeps,
                             double e_conv,
                             std::vector<double> noise) {
    const int K = fd_.norb;
    cleanup(); // at most ONE retained MPS, exactly as compute() does
    st_.K = K;
    st_.n_elec = n_elec_;
    st_.two_sz = two_sz_;
    st_.max_bond = max_bond;
    st_.use_ooc = opts_.ooc;
    (sys ? st_.CsysBc : st_.CenvBc) = std::move(chain);
    st_.trial_sys = sys;
    // The trial start carries isometries and nothing else: no operator blocks (there was no previous
    // Hamiltonian to renormalize any against) and no Ψ. That is exactly restart()'s trial start
    // contract, so the driver's existing path applies unchanged — an empty psi0 lands in an
    // already-empty guess slot and the first bond starts from Davidson's deterministic seed.
    st_.isometries_only = true;
    if (st_.use_ooc) {
        // The trial-start warm-up reads the chain back from the pager under OOC, so it has
        // to be THERE, not just in RAM. Creating the scratch here (instead of letting the driver
        // create it, which it only does for a non-resume run) is the one piece a fresh trial
        // start needs
        // that a restart() gets for free from the previous run's pager.
        st_.pager = std::make_unique<BlockPager>(opts_.scratch_dir.empty() ? ooc_scratch_root() : opts_.scratch_dir);
        st_.pager->share_root_entries();
        st_.ooc = std::make_unique<AsyncOoc>(*st_.pager);
        for (int k = 1; k <= K - 2; ++k)
            st_.pager->save_blockc(sys ? "Cs" : "Ce", k, (sys ? st_.CsysBc : st_.CenvBc)[static_cast<std::size_t>(k)]);
        compop_barrier(); // rank 0's shared copies are written before any rank reads them
    }
    RunOptions o = opts_;
    o.e_conv = e_conv;
    o.noise = std::move(noise);
    const double e = run_dmrg(fd_, n_elec_, two_sz_, max_bond, n_sweeps, o, &st_);
    dw_ = compop_last_dw();
    sweeps_done_ = compop_last_sweeps();
    converged_ = compop_last_converged();
    return e;
}

void Session::save_isometries(const std::string& dir) const {
    if (session_is_su2(st_))
        throw std::runtime_error("Session: save_isometries is not available in SU(2) mode yet");
    if (!st_.valid())
        throw std::runtime_error("Session: no retained MPS — call compute() first");
    if (compop_mpi().rank != 0)
        return;
    write_isometry_dir(dir, st_.K, st_.n_elec, st_.two_sz, /*sys=*/false, order_, [this](int k) {
        return st_.use_ooc ? st_.pager->load_blockc("Ce", k) : st_.CenvBc[static_cast<std::size_t>(k)];
    });
}

double Session::trial_isometries(const std::string& dir,
                                 int max_bond,
                                 int n_sweeps,
                                 double e_conv,
                                 std::vector<double> noise) {
    if (opts_.sym == SymMode::SU2)
        throw std::runtime_error("Session: trial_isometries is not available in SU(2) mode yet");
    namespace fs = std::filesystem;
    const int K = fd_.norb;
    std::vector<BlockC> chain;
    bool sys = false;
    agree_on([&] {
        if (n_sweeps < 1)
            throw std::runtime_error("Session: trial_isometries needs n_sweeps >= 1");
        if (!order_fixed_)
            throw std::runtime_error("Session: trial_isometries: the 'fiedler-mi' order is not chosen yet — call "
                                     "resolve_order() first");
        std::ifstream h(fs::path(dir) / "chain.txt");
        int k_saved = -1, n_saved = -1, s_saved = 0;
        if (!(h >> k_saved >> n_saved >> s_saved))
            throw std::runtime_error("Session: trial_isometries finds no complete save in " + dir);
        std::string side, sym, tag; // absent in earlier saves: the environment side, U(1), orbital order
        if (h >> side && side != "env" && side != "sys")
            throw std::runtime_error("Session: trial_isometries: unknown chain side '" + side + "' in " + dir);
        sys = side == "sys";
        if (h >> sym && sym != "u1")
            throw std::runtime_error("Session: trial_isometries: the save in " + dir + " is a " + sym
                                     + " chain, this session is U(1)");
        if (k_saved != K || n_saved != n_elec_ || s_saved != two_sz_)
            throw std::runtime_error("Session: trial_isometries: the save in " + dir + " is for "
                                     + std::to_string(k_saved) + " orbitals, N = " + std::to_string(n_saved)
                                     + ", 2Sz = " + std::to_string(s_saved));
        // The sites describe the orbitals of the saved order, so the session has to run in it.
        std::vector<int> saved = site_map_();
        if (h >> tag) {
            if (tag != "order")
                throw std::runtime_error("Session: trial_isometries: unreadable chain.txt in " + dir);
            for (int& o : saved)
                if (!(h >> o))
                    throw std::runtime_error("Session: trial_isometries: unreadable orbital order in " + dir);
        }
        if (saved != site_map_()) {
            std::string s;
            for (std::size_t i = 0; i < saved.size(); ++i)
                s += (i ? ", " : "") + std::to_string(saved[i]);
            throw std::runtime_error("Session: trial_isometries: the save in " + dir + " is in the orbital order [" + s
                                     + "], this session in a different one; construct it with reorder=[" + s + "]");
        }
        chain.assign(static_cast<std::size_t>(K), BlockC());
        for (int k = 1; k <= K - 2; ++k) {
            std::ifstream f(fs::path(dir) / ((sys ? "Cs_" : "Ce_") + std::to_string(k) + ".bin"), std::ios::binary);
            BlockC& c = chain[static_cast<std::size_t>(k)];
            c = read_isometry_file(f);
            if (!f || c.empty() || c.sysSide != sys)
                throw std::runtime_error("Session: trial_isometries cannot read site " + std::to_string(k) + " from "
                                         + dir);
        }
    });
    // The side decides the direction of the first half, so every rank must have read the same one.
    int sys_all = sys ? 1 : 0, sys_any = sys_all;
    compop_allreduce_min(sys_all);
    compop_allreduce_max(sys_any);
    if (sys_all != sys_any)
        throw std::runtime_error("Session: trial_isometries: the ranks read different chain sides from " + dir);
    return trial_start_(std::move(chain), sys, max_bond, n_sweeps, e_conv, std::move(noise));
}

namespace {
// Trivial identity isometry of a chain-edge superblock (vacuum ⊗ dot, or dot ⊗ vacuum): the
// single-site init blocks are never decimated, so no BlockC was stored for them — the mapping
// onto the init block's basis is the identity on the dot (the init basis is the site basis).
BlockC edge_blockc(bool sysSide) {
    const int nd = n_dot_states();
    DenseMatrix I(nd, nd, 0.0);
    std::vector<SZ> qn;
    for (int a = 0; a < nd; ++a) {
        I(a, a) = 1.0;
        qn.push_back(dot_qn(a));
    }
    return blockc_from_dense(I, qn, /*blockDim=*/1, sysSide);
}

double vn_entropy(std::vector<double> ev) { // von-Neumann entropy of a spectrum (nats)
    double S = 0.0;
    for (double p : ev)
        if (p > 1e-15)
            S -= p * std::log(p);
    return S;
}
double binary_entropy(double p) {
    double S = 0.0;
    if (p > 1e-15)
        S -= p * std::log(p);
    if (1.0 - p > 1e-15)
        S -= (1.0 - p) * std::log(1.0 - p);
    return S;
}

// The measurement-sweep hook (MeasureHook, driver.hpp): dispatch each bond's freshly solved
// Ψ to the active passes. cs is the isometry this bond's decimation produced; SpatialMiPass
// absorbs orbital b through it (edge identity at b = 0, none at the last bond) — the same
// isometry the sweep's own White prediction uses, so the aux recursion stays consistent with
// the state evolution.
struct SweepMeasureHook final : MeasureHook {
    MeasureSweep* meas = nullptr;
    RdmPass* rdm = nullptr;
    SpatialMiPass* mi = nullptr;
    int K = 0;
    // Only the RDM pass reads the environment block: the energy and mutual-information passes
    // take the system block alone (MeasureSweep::bond / SpatialMiPass::bond).
    bool needs_env_ab() const override { return rdm != nullptr; }
    void bond(const DotBlockVec& psi, const RenormBlock& Lb, const RenormBlock& Rb, int b, const BlockC* cs) override {
        if (meas)
            meas->bond(psi, Lb, b, sys_stash);
        if (rdm)
            rdm->bond(psi, Lb, Rb, b);
        if (mi) {
            if (b == 0) {
                const BlockC e = edge_blockc(/*sysSide=*/true);
                mi->bond(psi, Lb, b, K > 2 ? &e : nullptr);
            }
            else {
                mi->bond(psi, Lb, b, b < K - 2 ? cs : nullptr);
            }
        }
    }
};
} // namespace

void Session::measurement_sweep(bool want_rdm, bool want_mi) {
    if (!st_.valid() || st_.psi0.empty())
        throw std::runtime_error("Session: no retained MPS — call compute() first");
    // The spin-adapted run's hook sees the bond objects UNCOUPLED to the Abelian labels, which
    // is what lets MeasureSweep and RdmPass run on them unchanged. The two-orbital pass also
    // needs the bond's ISOMETRY in that representation (it grows its auxiliary transitions
    // through it) — that uncoupling does not exist yet.
    if (session_is_su2(st_) && want_mi)
        throw std::runtime_error("Session: the two-orbital mutual information is not available in "
                                 "SU(2) mode yet");
    // One warm resume sweep that ends FORWARD: a forward-retained state resumes backward first
    // (the driver's alternation), so it needs two halves; a backward-retained one needs one.
    const int nswp = st_.psi_fwd ? 2 : 1;
    MeasureSweep meas(true, st_.K, fd_.uhf);
    std::unique_ptr<RdmPass> rdm;
    if (want_rdm)
        rdm = std::make_unique<RdmPass>(st_.K, opts_.gpu);
    std::unique_ptr<SpatialMiPass> mi;
    if (want_mi)
        mi = std::make_unique<SpatialMiPass>(st_.K);
    SweepMeasureHook hook;
    hook.meas = &meas;
    hook.rdm = rdm.get();
    hook.mi = mi.get();
    hook.K = st_.K;
    RunOptions o = opts_;
    o.e_conv = 0.0; // the hooked run must execute exactly nswp sweeps (driver contract)
    // The measurement must not alter compute()'s reported figures — the state advances by one
    // (variationally never worse) sweep, but E/DW/sweeps/converged keep describing the compute.
    const double dw_keep = dw_;
    const int sweeps_keep = sweeps_done_;
    const bool conv_keep = converged_;
    run_dmrg(fd_, n_elec_, two_sz_, st_.max_bond, nswp, o, &st_, &hook);
    dw_ = dw_keep;
    sweeps_done_ = sweeps_keep;
    converged_ = conv_keep;
    { // Named phases, so a fault in these completions is reported against them.
        RssPhase _m("measure/finish");
        meas.finish(); // completes the cross-rank partials, publishes + logs (rank 0)
        meas_ = compop_measurements();
        to_orbital_order(meas_.orbital_entropy, order_, 1);
        to_orbital_order(meas_.spin_orbital_entropy, order_, 1, 2);
        measured_ = true;
    }
    if (rdm) {
        RssPhase _r("measure/rdm-finish");
        rdm_ = rdm->finish();
        for (std::vector<double>* d : {&rdm_.dm1a, &rdm_.dm1b})
            to_orbital_order(*d, order_, 2);
        for (std::vector<double>* d : {&rdm_.dm2aa, &rdm_.dm2ab, &rdm_.dm2bb})
            to_orbital_order(*d, order_, 4);
        rdm_done_ = true;
    }
    if (mi) {
        RssPhase _i("measure/mi-finish");
        mi_s2_ = mi->finish();
        to_orbital_order(mi_s2_, order_, 2);
        mi_done_ = true;
    }
}

std::vector<double> Session::mutual_information(bool spin_orbital) {
    const int K = st_.K;
    auto d2 = [&](const std::vector<double>& g, int p, int q, int r, int s) {
        return g[((static_cast<std::size_t>(p) * K + q) * K + r) * K + s];
    };
    if (spin_orbital) {
        ensure_rdm(); // this variant assembles exactly from the 1-/2-RDMs
        // Two-SPIN-orbital RDMs assemble EXACTLY from the 1-/2-RDMs: in a fixed (N, 2Sz) sector
        // the 4×4 pair matrix is diagonal except the single-occupation off-diagonal γ^σ_pq (only
        // for equal spins). Eigenvalues: ⟨nn⟩, 1−n_u−n_v+⟨nn⟩, and the 2×2 block
        // [[n_u−⟨nn⟩, γ],[γ, n_v−⟨nn⟩]]. The pairs run in site order (o maps a site to its
        // orbital), so a reordered run evaluates every pair as an unreordered one of its chain.
        const std::vector<int> o = site_map_();
        const int n = 2 * K;
        std::vector<double> I(static_cast<std::size_t>(n) * n, 0.0);
        auto occ = [&](int p, int sp) {
            const std::vector<double>& d = sp == 0 ? rdm_.dm1a : rdm_.dm1b;
            return d[static_cast<std::size_t>(o[p]) * K + o[p]];
        };
        auto nn = [&](int p, int sp, int q, int sq) { // ⟨n_{pσ} n_{qτ}⟩
            const int P = o[p], Q = o[q];
            if (sp == 0 && sq == 0)
                return d2(rdm_.dm2aa, P, P, Q, Q);
            if (sp == 1 && sq == 1)
                return d2(rdm_.dm2bb, P, P, Q, Q);
            return sp == 0 ? d2(rdm_.dm2ab, P, P, Q, Q) : d2(rdm_.dm2ab, Q, Q, P, P);
        };
        for (int u = 0; u < n; ++u)
            for (int v = u + 1; v < n; ++v) {
                const int p = u / 2, sp = u % 2, q = v / 2, sq = v % 2;
                const double nu = occ(p, sp), nv = occ(q, sq), w = nn(p, sp, q, sq);
                double g = 0.0;
                if (sp == sq && p != q) {
                    const std::vector<double>& d = sp == 0 ? rdm_.dm1a : rdm_.dm1b;
                    g = d[static_cast<std::size_t>(o[p]) * K + o[q]];
                }
                const double a = nu - w, bqv = nv - w;
                const double h = 0.5 * (a + bqv), det = std::sqrt(0.25 * (a - bqv) * (a - bqv) + g * g);
                const double S2 = vn_entropy({w, 1.0 - nu - nv + w, h + det, h - det});
                const double mi = 0.5 * (binary_entropy(nu) + binary_entropy(nv) - S2);
                const std::size_t U = static_cast<std::size_t>(o[p]) * 2 + sp,
                                  V = static_cast<std::size_t>(o[q]) * 2 + sq;
                I[U * n + V] = mi;
                I[V * n + U] = mi;
            }
        return I;
    }
    // ---- Spatial: two-orbital RDMs via the aux-transition pass (rdm.hpp), evaluated during the
    // measurement sweep (hook); the pair entropies are cached.
    if (!mi_done_)
        measurement_sweep(/*want_rdm=*/rdm_done_, /*want_mi=*/true);
    std::vector<double> I(static_cast<std::size_t>(K) * K, 0.0);
    for (int p = 0; p < K; ++p)
        for (int qq = p + 1; qq < K; ++qq) {
            const double s1p = meas_.orbital_entropy[static_cast<std::size_t>(p)];
            const double s1q = meas_.orbital_entropy[static_cast<std::size_t>(qq)];
            const double mi = 0.5 * (s1p + s1q - mi_s2_[static_cast<std::size_t>(p) * K + qq]);
            I[static_cast<std::size_t>(p) * K + qq] = mi;
            I[static_cast<std::size_t>(qq) * K + p] = mi;
        }
    return I;
}

void Session::cleanup() {
    st_ = SessionState(); // ooc drains, then the pager removes the scratch directory
    measured_ = false;
    meas_ = Measurements();
    rdm_done_ = false;
    rdm_ = RdmResults();
    mi_done_ = false;
    mi_s2_.clear();
}

double Session::measure_s2() {
    ensure_measured();
    return meas_.s2;
}

std::vector<double> Session::orbital_entropy() {
    ensure_measured();
    return meas_.orbital_entropy;
}

std::vector<double> Session::spin_orbital_entropy() {
    ensure_measured();
    return meas_.spin_orbital_entropy;
}

void Session::ensure_measured() {
    if (measured_)
        return;
    // Refresh every already-cached pass in the same sweep so all results describe one state.
    measurement_sweep(/*want_rdm=*/rdm_done_, /*want_mi=*/mi_done_);
}

void Session::ensure_rdm() {
    if (rdm_done_)
        return;
    // Multi-rank: NO store is ever completed or transferred. The element→bond assignment
    // guarantees at most ONE owned-share object per element (the R-side A/B pair; the L side
    // uses replicated cre/des only), so RdmPass evaluates each element on that pair's owner
    // rank from its own share, and finish() sums the per-rank partial arrays (a ~K^4-double
    // allreduce). Peak memory equals the serial pass; the work parallelizes ~1/np.
    // Collective: every rank must call the RDM entry points in the same order.
    measurement_sweep(/*want_rdm=*/true, /*want_mi=*/mi_done_);
}

const RdmResults& Session::rdms() {
    ensure_rdm();
    return rdm_;
}

double Session::measure_s2_ovlp(const std::vector<double>& ab_ovlp) {
    ensure_rdm();
    const int K = st_.K;
    if (static_cast<int>(ab_ovlp.size()) != K * K)
        throw std::runtime_error("Session: ab_ovlp must be norb x norb");
    // Port of pyscf's fci.spin_op.spin_square_general with orthonormal α / β sets:
    // ovlpaa = ovlpbb = 1, ovlpab = W, ovlpba = Wᵀ.
    // The sums run in site order (o maps a site to its orbital), the order the chain measured in.
    const std::vector<int> o = site_map_();
    const std::vector<double>&daa = rdm_.dm2aa, &dab = rdm_.dm2ab, &dbb = rdm_.dm2bb;
    auto at = [&](const std::vector<double>& g, int p, int q, int r, int s) {
        return g[((static_cast<std::size_t>(o[p]) * K + o[q]) * K + o[r]) * K + o[s]];
    };
    auto W = [&](int i, int j) { return ab_ovlp[static_cast<std::size_t>(o[i]) * K + o[j]]; };
    double na = 0.0, nb = 0.0;
    for (int p = 0; p < K; ++p) {
        na += rdm_.dm1a[static_cast<std::size_t>(o[p]) * K + o[p]];
        nb += rdm_.dm1b[static_cast<std::size_t>(o[p]) * K + o[p]];
    }
    double ssz = 0.0;
    for (int p = 0; p < K; ++p)
        for (int r = 0; r < K; ++r)
            ssz += at(daa, p, p, r, r) - 2.0 * at(dab, p, p, r, r) + at(dbb, p, p, r, r);
    ssz = 0.25 * ssz + 0.25 * (na + nb);
    // ssxy = ½ [ Σ dm2baab[i,j,k,l]·ovlpba[i,j]·ovlpab[k,l]
    //          + Σ dm2abba[i,j,k,l]·ovlpab[i,j]·ovlpba[k,l] + n_α + n_β ]
    // with dm2abba[i,j,k,l] = −dm2ab[i,l,k,j] and dm2baab[i,j,k,l] = −dm2ab[k,j,i,l].
    double sxy = 0.0;
    for (int i = 0; i < K; ++i)
        for (int j = 0; j < K; ++j)
            for (int kk = 0; kk < K; ++kk)
                for (int l = 0; l < K; ++l) {
                    sxy -= at(dab, kk, j, i, l) * W(j, i) * W(kk, l); // baab · ovlpba · ovlpab
                    sxy -= at(dab, i, l, kk, j) * W(i, j) * W(l, kk); // abba · ovlpab · ovlpba
                }
    const double ssxy = 0.5 * (sxy + na + nb);
    return ssz + ssxy;
}

} // namespace compop
