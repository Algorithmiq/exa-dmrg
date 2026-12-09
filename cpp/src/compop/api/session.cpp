// Copyright 2026 Algorithmiq
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Session — see session.hpp. compute() delegates to the sweep driver with the keep hook.
// Measurements run as a measurement sweep: one extra frozen resume sweep ending forward. No bond is
// solved; the retained Ψ is carried across the bonds by the sweep's decimation and prediction, and
// every requested observable measures it against the live blocks through the driver's BondVisitor, so
// the operators and the state of a bond share their bases. The
// retained state is the one this sweep leaves behind. The chain edges (the un-truncated single-site
// init blocks) use trivial identity isometries.
#include "compop/api/session.hpp"

#include <algorithm>
#include "compop/util/rssmark.hpp" // RssPhase — names the post-sweep completions for the crash report

#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "compop/backend/device.hpp"
#include "compop/comm/gpu_layout.hpp" // compop_gpu_setup: the device of an overlap
#include "compop/comm/mpi.hpp"
#include "compop/state/uncouple_su2.hpp" // the uncoupled view of a spin-adapted state
#include "compop/store/serialize.hpp"    // the isometry saves
#include "compop/sweep/checkpoint.hpp"   // save_isometries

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
void share_integrals(const Comm& comm, FCIDUMP& fd, int n_elec, int two_sz) {
    if (comm.size <= 1)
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
        throw std::invalid_argument("MPI rank " + std::to_string(comm.rank)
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
void share_reorder(const Comm& comm, ReorderOptions& r, SymMode& sym) {
    if (comm.size <= 1)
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
      comm_(compop_mpi_set(opts_.comm)),
      dw_(std::numeric_limits<double>::quiet_NaN()),
      energy_(std::numeric_limits<double>::quiet_NaN()) {
    // the runs open the engine's communicator, never the caller's again, whose handle MPI may give
    // to another communicator once it is freed
    opts_.comm = comm_.handle;
    share_integrals(comm_, fd_, n_elec_, two_sz_);
    share_reorder(comm_, opts_.reorder, opts_.sym);
    init_order();
}

Session::Session(FCIDUMP fd, int n_elec, int two_sz, RunOptions opts, Shared)
    : fd_(std::move(fd)),
      opts_(std::move(opts)),
      n_elec_(n_elec),
      two_sz_(two_sz),
      comm_(compop_mpi_set(opts_.comm)),
      dw_(std::numeric_limits<double>::quiet_NaN()),
      energy_(std::numeric_limits<double>::quiet_NaN()) {
    opts_.comm = comm_.handle;
    init_order();
}

void Session::init_order() {
    const CommScope comm_scope(comm_); // this session's communicator outside its runs
    opts_.site_order.clear();
    order_.clear();
    order_fixed_ = true;
    // The options are rank 0's on every rank, so these throw on every rank alike.
    const ReorderOptions& r = opts_.reorder;
    const bool root = comm_.root();
    if (r.mode == ReorderMode::FiedlerMi && (r.probe_sweeps < 1 || r.probe_bond < 0))
        throw std::invalid_argument("Session: the reorder probe needs probe_sweeps >= 1 and probe_bond >= 0");
    switch (r.mode) {
        case ReorderMode::Off:
            break;
        case ReorderMode::Explicit:
            set_order(r.order);
            break;
        case ReorderMode::Fiedler:
            set_order(root ? fiedler_order(exchange_interaction_matrix(fd_), fd_.norb) : std::vector<int>());
            break;
        case ReorderMode::FiedlerMi:
            order_fixed_ = false;
            break;
    }
}

void Session::set_order(std::vector<int> order) {
    const CommScope comm_scope(comm_); // this session's communicator outside its runs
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

std::vector<int> Session::site_map() const {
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
    const CommScope comm_scope(comm_); // this session's communicator outside its runs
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
    if (comm_.root() && opts_.profiling >= 1)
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
    set_order(comm_.root() ? fiedler_order(mi, fd_.norb) : std::vector<int>());
}

double Session::compute(int max_bond,
                        int n_sweeps,
                        int warmup_bond,
                        double e_conv,
                        std::vector<double> noise,
                        int e_conv_min_sweeps) {
    const CommScope comm_scope(comm_); // this session's communicator outside its runs
    cleanup();                         // at most one retained MPS — drop the previous state (and its scratch) first
    resolve_order(max_bond, warmup_bond, noise);
    RunOptions o = opts_;
    o.warmup_bond = warmup_bond;
    o.e_conv = e_conv;
    o.e_conv_min_sweeps = e_conv_min_sweeps;
    o.noise = std::move(noise);
    return run(max_bond, n_sweeps, o);
}

double Session::project(int max_bond, int n_sweeps, double e_conv, std::vector<double> noise, int e_conv_min_sweeps) {
    const CommScope comm_scope(comm_); // this session's communicator outside its runs
    agree_on([&] {
        if (!st_.valid() || st_.psi.empty())
            throw std::runtime_error("Session: no retained MPS — call compute() first");
        if (n_sweeps < 1)
            throw std::runtime_error("Session: project needs n_sweeps >= 1");
    });
    measured_ = false; // the projected state replaces the measured one
    meas_ = Measurements();
    rdm_done_ = false;
    rdms_.clear();
    sa_rdm_ = RdmResults();
    mi_done_ = false;
    mi_s2_.clear();
    RunOptions o = opts_;
    o.e_conv = e_conv;
    o.e_conv_min_sweeps = e_conv_min_sweeps;
    o.noise = std::move(noise);
    // st_ holds a valid state → run_dmrg resumes from it (skips the warm-up, starts with the half
    // opposite to the one the retained state ended on, re-decimates to the new max_bond) and re-retains.
    return run(max_bond, n_sweeps, o);
}

double Session::restart(FCIDUMP fd,
                        int max_bond,
                        int n_sweeps,
                        double e_conv,
                        std::vector<double> noise,
                        int e_conv_min_sweeps,
                        std::optional<int> nroots,
                        std::optional<std::vector<double>> weights) {
    const CommScope comm_scope(comm_); // this session's communicator outside its runs
    RunOptions roots = opts_;
    if (nroots) {
        roots.nroots = *nroots;
        roots.weights = weights.value_or(std::vector<double>());
    }
    else if (weights) {
        roots.weights = *weights;
    }
    agree_on([&] {
        run_weights(roots); // throws on a root count or weights a run refuses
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
    share_integrals(comm_, fd, n_elec_, two_sz_);
    if (!order_.empty())
        permute_orbitals(fd, order_);
    // The retained observables describe the old Hamiltonian's state — drop them before the state
    // they belong to disappears, exactly as project() does.
    measured_ = false;
    meas_ = Measurements();
    rdm_done_ = false;
    rdms_.clear();
    sa_rdm_ = RdmResults();
    mi_done_ = false;
    mi_s2_.clear();
    fd_ = std::move(fd);
    opts_.nroots = roots.nroots;
    opts_.weights = std::move(roots.weights);
    RunOptions o = opts_;
    o.e_conv = e_conv;
    o.e_conv_min_sweeps = e_conv_min_sweeps;
    o.noise = std::move(noise);
    // isometries_only makes the driver trial start: it runs the warm-up (the blocks must be rebuilt
    // for the new integrals) but takes each isometry from the retained state instead of deriving
    // it from this Hamiltonian's block-H eigenbasis. See StartState (sweep/start_state.hpp).
    st_.isometries_only = true;
    return run(max_bond, n_sweeps, o);
}

state::Mps Session::export_isometries() const {
    const CommScope comm_scope(comm_); // this session's communicator outside its runs
    if (!st_.valid())
        throw std::runtime_error("Session: no retained MPS — call compute() first");
    return state::from_retained(st_, order_, state::Part::Chain);
}

state::Mps Session::export_state() const {
    const CommScope comm_scope(comm_); // this session's communicator outside its runs
    if (!st_.valid() || st_.psi.empty())
        throw std::runtime_error("Session: no retained MPS — call compute() first");
    state::Mps m = state::from_retained(st_, order_, state::Part::State);
    // A spin-adapted state goes out as its highest member, through the uncoupled view.
    return session_is_su2(st_) ? state::uncouple(m, two_sz_) : m;
}

MpsChain Session::chain(int root) const {
    const CommScope comm_scope(comm_); // this session's communicator outside its runs
    if (!st_.valid() || st_.psi.empty())
        throw std::runtime_error("Session: no retained MPS — call compute() first");
    if (root < 0 || root >= st_.psi.nroots())
        throw std::out_of_range("Session: no root " + std::to_string(root) + " (the state holds "
                                + std::to_string(st_.psi.nroots()) + ")");
    // The overlap reads U(1) labels: a spin-adapted state is read as its uncoupled highest member.
    if (session_is_su2(st_))
        return state::to_chain(std::make_shared<const state::Mps>(export_state()), root);
    const int K = st_.K;
    if (K < 4)
        throw std::runtime_error("Session: overlap needs at least 4 orbitals, got " + std::to_string(K));
    // As in export_state(): away from a chain end the other side holds stale isometries.
    if (st_.psi_bond != (st_.psi_fwd ? K - 2 : 0))
        throw std::runtime_error("Session: overlap expects the retained centre at bond "
                                 + std::to_string(st_.psi_fwd ? K - 2 : 0) + ", found bond "
                                 + std::to_string(st_.psi_bond));
    const RetainedState* st = &st_;
    const bool sys = st_.psi_fwd;
    auto iso = [st, sys](int k) -> std::shared_ptr<const BlockC> {
        if (st->use_ooc)
            return std::make_shared<const BlockC>(st->pager->load_blockc(sys ? "Cs" : "Ce", k));
        const std::vector<BlockC>& v = sys ? st->CsysBc : st->CenvBc;
        if (k < 0 || k >= static_cast<int>(v.size()))
            return nullptr;
        return std::shared_ptr<const BlockC>(std::shared_ptr<const BlockC>(), &v[static_cast<std::size_t>(k)]);
    };
    return MpsChain(K, SZ(st_.n_elec, st_.two_sz), sys, &st_.psi.root(root), iso);
}

double Session::overlap(const MpsChain& a, const MpsChain& b, int gpu) const {
    const CommScope comm_scope(comm_); // this session's communicator outside its runs
    const bool use_gpu = gpu < 0 ? opts_.gpu : gpu != 0;
    // The device a run would pick, for a session that has not run yet; not collective.
    if (use_gpu)
        compop_gpu_setup(opts_.gpu_device, true, false);
    return mps_overlap(a, b, use_gpu);
}

double Session::trial_mps(const state::Mps& chain,
                          int max_bond,
                          int n_sweeps,
                          double e_conv,
                          double tol,
                          std::vector<double> noise) {
    const CommScope comm_scope(comm_); // this session's communicator outside its runs
    const int K = fd_.norb;
    const SymMode labels = opts_.sym == SymMode::SU2 ? SymMode::SU2 : SymMode::U1;
    const auto bad = [](const std::string& m) { throw std::runtime_error("Session: " + m); };
    agree_on([&] {
        if (n_sweeps < 1)
            throw std::runtime_error("Session: trial_mps needs n_sweeps >= 1");
        if (!order_fixed_)
            throw std::runtime_error("Session: trial_mps: the 'fiedler-mi' order is not chosen yet — call "
                                     "resolve_order() and build the trial in order()");
        // The finite check comes first inside validate(): a NaN passes every comparison, and it
        // would break the checksum compare below (NaN != NaN) as a rank disagreement it is not.
        state::validate(chain, tol);
        if (chain.has_centre())
            bad("trial_mps takes an isometry chain, not a state with a centre");
        if (chain.norb != K)
            bad("trial_mps: the chain spans " + std::to_string(chain.norb) + " orbitals, this session "
                + std::to_string(K));
        if (chain.sym != labels)
            bad(std::string("trial_mps: the chain is ") + (chain.sym == SymMode::SU2 ? "an SU(2)" : "a U(1)")
                + " one, this session is " + (labels == SymMode::SU2 ? "SU(2)" : "U(1)"));
        if (!chain.order.empty() && chain.order != site_map())
            bad("trial_mps: the chain is in a different orbital order than this session (see order())");
    });
    // Under MPI every rank must pass the same chain: it fixes the renormalized bases, ranks that
    // disagree build different block structures and the per-Davidson-iteration Allreduce then
    // sums partial σ of different operators. Checksum and compare against rank 0 rather than
    // broadcast — this is a caller bug (each rank converted its own CI vector).
    if (comm_.size > 1) {
        double sum = static_cast<double>(chain.gauge);
        for (int k = 0; k < K; ++k) { // fixed traversal: a deterministic summation order
            for (const state::SiteBlock& b : chain.sites[static_cast<std::size_t>(k)]) {
                sum += k + 7.0 * b.n + 13.0 * b.block + 17.0 * b.kept;
                const std::vector<double>& d = b.m.data();
                for (std::size_t i = 0; i < d.size(); ++i)
                    sum += d[i] * static_cast<double>(i % 97 + 1);
            }
        }
        for (const std::vector<SecRange>& t : chain.bonds)
            for (const SecRange& q : t)
                sum += 3.0 * q.q.n + 5.0 * q.q.two_sz + 11.0 * q.len;
        double root = sum;
        compop_bcast_double(root);
        int differs = (sum == root) ? 0 : 1;
        compop_allreduce_max(differs);
        if (differs)
            bad("trial_mps was given different isometries on different ranks");
    }
    // Nothing above touched the session: a rejected chain leaves a retained MPS intact.
    return trial_start(state::to_blockc(chain),
                       chain.gauge == state::Gauge::Left,
                       max_bond,
                       n_sweeps,
                       e_conv,
                       std::move(noise));
}

double Session::trial_start(std::vector<BlockC> chain,
                            bool sys,
                            int max_bond,
                            int n_sweeps,
                            double e_conv,
                            std::vector<double> noise,
                            StateBlock centre,
                            EnergyRecord record) {
    const CommScope comm_scope(comm_); // this session's communicator outside its runs
    const int K = fd_.norb;
    cleanup(); // at most one retained MPS, exactly as compute() does
    st_.K = K;
    st_.n_elec = n_elec_;
    st_.two_sz = two_sz_;
    st_.max_bond = max_bond;
    st_.use_ooc = opts_.ooc;
    st_.sym = opts_.sym == SymMode::SU2 ? SymMode::SU2 : SymMode::U1;
    (sys ? st_.CsysBc : st_.CenvBc) = std::move(chain);
    st_.trial_sys = sys;
    // The trial start carries isometries, no operator blocks (there was no previous Hamiltonian to
    // renormalize any against) and, from a save, the state at the chain end the run starts from.
    // That is restart()'s trial start contract: the first bond starts from the state, or without
    // one from Davidson's deterministic seed.
    st_.isometries_only = true;
    st_.psi = std::move(centre);
    st_.psi_fwd = sys;
    st_.psi_bond = sys ? K - 2 : 0;
    st_.record = std::move(record);
    if (st_.use_ooc) {
        // The trial-start warm-up reads the chain back from the pager under OOC, so it has
        // to be there, not just in RAM. Creating the scratch here (instead of letting the driver
        // create it, which it only does for a non-resume run) is the one piece a fresh trial
        // start needs
        // that a restart() gets for free from the previous run's pager.
        st_.pager =
            std::make_unique<BlockPager>(opts_.scratch_dir.empty() ? ooc_scratch_root() : opts_.scratch_dir, st_.sym);
        st_.pager->share_root_entries();
        st_.ooc = std::make_unique<AsyncOoc>(*st_.pager);
        for (int k = 1; k <= K - 2; ++k)
            st_.pager->save_blockc(sys ? "Cs" : "Ce", k, (sys ? st_.CsysBc : st_.CenvBc)[static_cast<std::size_t>(k)]);
        compop_barrier(); // rank 0's shared copies are written before any rank reads them
    }
    RunOptions o = opts_;
    o.e_conv = e_conv;
    o.noise = std::move(noise);
    return run(max_bond, n_sweeps, o);
}

void Session::save_isometries(const std::string& dir) const {
    const CommScope comm_scope(comm_); // this session's communicator outside its runs
    if (!st_.valid())
        throw std::runtime_error("Session: no retained MPS — call compute() first");
    EnergyRecord best;
    if (std::isfinite(energy_) && !energies_.empty()) {
        best.energy = energy_;
        best.energies = energies_;
        best.weights = weights_;
        best.max_bond = st_.max_bond;
        best.integrals = integral_fingerprint(fd_);
    }
    Checkpointer::save_retained(dir, st_, order_, best, comm_);
}

double Session::trial_isometries(const std::string& dir,
                                 int max_bond,
                                 int n_sweeps,
                                 double e_conv,
                                 std::vector<double> noise) {
    const CommScope comm_scope(comm_); // this session's communicator outside its runs
    const int K = fd_.norb;
    const SymMode labels = opts_.sym == SymMode::SU2 ? SymMode::SU2 : SymMode::U1;
    state::Mps chain;
    StateBlock centre;
    EnergyRecord record;
    agree_on([&] {
        if (n_sweeps < 1)
            throw std::runtime_error("Session: trial_isometries needs n_sweeps >= 1");
        if (!order_fixed_)
            throw std::runtime_error("Session: trial_isometries: the 'fiedler-mi' order is not chosen yet — call "
                                     "resolve_order() first");
        const ChainManifest m = read_chain_manifest(dir);
        if (m.sym != labels)
            throw std::runtime_error("Session: trial_isometries: the save in " + dir + " is "
                                     + (m.sym == SymMode::SU2 ? "an SU(2)" : "a U(1)") + " chain, this session is "
                                     + (labels == SymMode::SU2 ? "SU(2)" : "U(1)"));
        if (m.norb != K || m.target != SZ{n_elec_, two_sz_})
            throw std::runtime_error("Session: trial_isometries: the save in " + dir + " is for "
                                     + std::to_string(m.norb) + " orbitals, N = " + std::to_string(m.target.n)
                                     + ", 2Sz = " + std::to_string(m.target.two_sz));
        // The sites describe the orbitals of the saved order, so the session has to run in it.
        if (m.order != site_map()) {
            std::string s;
            for (std::size_t i = 0; i < m.order.size(); ++i)
                s += (i ? ", " : "") + std::to_string(m.order[i]);
            throw std::runtime_error("Session: trial_isometries: the save in " + dir + " is in the orbital order [" + s
                                     + "], this session in a different one; construct it with reorder=[" + s + "]");
        }
        chain = state::from_chain(read_isometry_dir(dir, m),
                                  m.sym,
                                  m.sys ? state::Gauge::Left : state::Gauge::Right,
                                  m.target,
                                  order_);
        state::validate(chain);
        centre = read_centre(dir, m);
        record = m.best;
    });
    // The side decides the direction of the first half, so every rank must have read the same one.
    const bool sys = chain.gauge == state::Gauge::Left;
    int sys_all = sys ? 1 : 0, sys_any = sys_all;
    compop_allreduce_min(sys_all);
    compop_allreduce_max(sys_any);
    if (sys_all != sys_any)
        throw std::runtime_error("Session: trial_isometries: the ranks read different chain sides from " + dir);
    return trial_start(state::to_blockc(chain),
                       sys,
                       max_bond,
                       n_sweeps,
                       e_conv,
                       std::move(noise),
                       std::move(centre),
                       std::move(record));
}

namespace {
double vn_entropy(std::vector<double> ev) { // von-Neumann entropy of a spectrum (nats)
    double S = 0.0;
    for (double p : ev)
        if (p > 1e-15)
            S -= p * std::log(p);
    return S;
}
// −p ln p − (1 − p) ln(1 − p), in nats.
double binary_entropy(double p) {
    double S = 0.0;
    if (p > 1e-15)
        S -= p * std::log(p);
    if (1.0 - p > 1e-15)
        S -= (1.0 - p) * std::log(1.0 - p);
    return S;
}
} // namespace

void Session::measurement_sweep(bool want_rdm, bool want_mi) {
    const CommScope comm_scope(comm_); // this session's communicator outside its runs
    if (!st_.valid() || st_.psi.empty())
        throw std::runtime_error("Session: no retained MPS — call compute() first");
    // One warm resume sweep that ends forward: a forward-retained state resumes backward first
    // (the driver's alternation), so it needs two halves; a backward-retained one needs one.
    const int nswp = st_.psi_fwd ? 2 : 1;
    SpinEntropy meas(st_.K, fd_.uhf);
    std::unique_ptr<Rdm12> rdm;
    if (want_rdm)
        rdm = std::make_unique<Rdm12>(st_.K, opts_.gpu, st_.psi.nroots());
    std::unique_ptr<PairEntropy> mi;
    if (want_mi)
        mi = std::make_unique<PairEntropy>(st_.K);
    BondVisitor visit;
    visit.add(meas);
    if (rdm)
        visit.add(*rdm);
    if (mi)
        visit.add(*mi);
    RunOptions o = opts_;
    o.e_conv = 0.0; // the measuring run must execute exactly nswp sweeps (driver contract)
    // The measurement solves nothing: its result is not recorded, and E/dw/sweeps/converged keep
    // describing the compute.
    run_dmrg(fd_, n_elec_, two_sz_, st_.max_bond, nswp, o, &st_, &visit);
    { // Named phases, so a fault in these completions is reported against them.
        RssPhase _m("measure/finish");
        meas.finish(); // completes the cross-rank partials, logs on rank 0
        meas_ = meas.result();
        to_orbital_order(meas_.orbital_entropy, order_, 1);
        to_orbital_order(meas_.spin_orbital_entropy, order_, 1, 2);
        measured_ = true;
    }
    if (rdm) {
        RssPhase _r("measure/rdm-finish");
        rdm->finish();
        rdms_.clear();
        sa_rdm_ = RdmResults();
        for (int i = 0; i < rdm->nroots(); ++i) {
            RdmResults& r = rdms_.emplace_back(std::move(rdm->result(i)));
            for (std::vector<double>* d : {&r.dm1a, &r.dm1b})
                to_orbital_order(*d, order_, 2);
            for (std::vector<double>* d : {&r.dm2aa, &r.dm2ab, &r.dm2bb})
                to_orbital_order(*d, order_, 4);
        }
        rdm_done_ = true;
    }
    if (mi) {
        RssPhase _i("measure/mi-finish");
        mi->finish();
        mi_s2_ = std::move(mi->result());
        to_orbital_order(mi_s2_, order_, 2);
        mi_done_ = true;
    }
}

std::vector<double> Session::mutual_information(bool spin_orbital) {
    const CommScope comm_scope(comm_); // this session's communicator outside its runs
    const int K = st_.K;
    auto d2 = [&](const std::vector<double>& g, int p, int q, int r, int s) {
        return g[((static_cast<std::size_t>(p) * K + q) * K + r) * K + s];
    };
    if (spin_orbital) {
        ensure_rdm(); // this variant assembles exactly from the 1-/2-RDMs
        const RdmResults& r0 = rdms_.at(0);
        // Two-spin-orbital RDMs assemble exactly from the 1-/2-RDMs: in a fixed (N, 2Sz) sector
        // the 4×4 pair matrix is diagonal except the single-occupation off-diagonal γ^σ_pq (only
        // for equal spins). Eigenvalues: ⟨nn⟩, 1−n_u−n_v+⟨nn⟩, and the 2×2 block
        // [[n_u−⟨nn⟩, γ],[γ, n_v−⟨nn⟩]]. The pairs run in site order (o maps a site to its
        // orbital), so a reordered run evaluates every pair as an unreordered one of its chain.
        const std::vector<int> o = site_map();
        const int n = 2 * K;
        std::vector<double> I(static_cast<std::size_t>(n) * n, 0.0);
        auto occ = [&](int p, int sp) {
            const std::vector<double>& d = sp == 0 ? r0.dm1a : r0.dm1b;
            return d[static_cast<std::size_t>(o[p]) * K + o[p]];
        };
        auto nn = [&](int p, int sp, int q, int sq) { // ⟨n_{pσ} n_{qτ}⟩
            const int P = o[p], Q = o[q];
            if (sp == 0 && sq == 0)
                return d2(r0.dm2aa, P, P, Q, Q);
            if (sp == 1 && sq == 1)
                return d2(r0.dm2bb, P, P, Q, Q);
            return sp == 0 ? d2(r0.dm2ab, P, P, Q, Q) : d2(r0.dm2ab, Q, Q, P, P);
        };
        for (int u = 0; u < n; ++u)
            for (int v = u + 1; v < n; ++v) {
                const int p = u / 2, sp = u % 2, q = v / 2, sq = v % 2;
                const double nu = occ(p, sp), nv = occ(q, sq), w = nn(p, sp, q, sq);
                double g = 0.0;
                if (sp == sq && p != q) {
                    const std::vector<double>& d = sp == 0 ? r0.dm1a : r0.dm1b;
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
    // ---- Spatial: two-orbital RDMs via the aux-transition pass (pair_entropy.hpp), evaluated during the
    // measurement sweep; the pair entropies are cached.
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

double Session::run(int max_bond, int n_sweeps, const RunOptions& o) {
    const CommScope comm_scope(comm_); // this session's communicator outside its runs
    const RunResult r = run_dmrg(fd_, n_elec_, two_sz_, max_bond, n_sweeps, o, &st_);
    dw_ = r.discarded; // the final sweep's max — pairs with the energy for extrapolation
    energy_ = r.energy;
    energies_ = r.energies;
    weights_ = r.weights;
    sweep_energies_ = r.sweep_energies;
    sweeps_done_ = r.sweeps;
    converged_ = r.converged;
    return r.energy;
}

bool Session::can_restart(const RetainedKey& want) const {
    return st_.valid() && st_.key() == want;
}

void Session::cleanup() {
    const CommScope comm_scope(comm_); // this session's communicator outside its runs
    st_ = RetainedState();             // ooc drains, then the pager removes the scratch directory
    measured_ = false;
    meas_ = Measurements();
    rdm_done_ = false;
    rdms_.clear();
    sa_rdm_ = RdmResults();
    mi_done_ = false;
    mi_s2_.clear();
}

double Session::measure_s2(int root) {
    if (root != 0) {
        std::vector<double> one(static_cast<std::size_t>(st_.K) * static_cast<std::size_t>(st_.K), 0.0);
        for (int p = 0; p < st_.K; ++p)
            one[static_cast<std::size_t>(p) * static_cast<std::size_t>(st_.K) + static_cast<std::size_t>(p)] = 1.0;
        return measure_s2_ovlp(one, root);
    }
    ensure_measured();
    return meas_.s2;
}

std::vector<double> Session::orbital_entropy() {
    const CommScope comm_scope(comm_); // this session's communicator outside its runs
    ensure_measured();
    return meas_.orbital_entropy;
}

std::vector<double> Session::spin_orbital_entropy() {
    const CommScope comm_scope(comm_); // this session's communicator outside its runs
    ensure_measured();
    return meas_.spin_orbital_entropy;
}

void Session::ensure_measured() {
    const CommScope comm_scope(comm_); // this session's communicator outside its runs
    if (measured_)
        return;
    // Refresh every already-cached pass in the same sweep so all results describe one state.
    measurement_sweep(/*want_rdm=*/rdm_done_, /*want_mi=*/mi_done_);
}

void Session::ensure_rdm() {
    const CommScope comm_scope(comm_); // this session's communicator outside its runs
    if (rdm_done_)
        return;
    // Multi-rank: no store is ever completed or transferred. The element→bond assignment
    // guarantees at most one owned-share object per element (the R-side A/B pair; the L side
    // uses replicated cre/des only), so Rdm12 evaluates each element on that pair's owner
    // rank from its own share, and finish() sums the per-rank partial arrays (a ~K^4-double
    // allreduce). Peak memory equals the serial pass; the work parallelizes ~1/np.
    // Collective: every rank must call the RDM entry points in the same order.
    measurement_sweep(/*want_rdm=*/true, /*want_mi=*/mi_done_);
}

const RdmResults& Session::rdms(int root) {
    const CommScope comm_scope(comm_); // this session's communicator outside its runs
    ensure_rdm();
    if (root < 0 || root >= static_cast<int>(rdms_.size()))
        throw std::out_of_range("Session: no root " + std::to_string(root) + " (the state holds "
                                + std::to_string(rdms_.size()) + ")");
    return rdms_[static_cast<std::size_t>(root)];
}

const RdmResults& Session::sa_rdms() {
    const CommScope comm_scope(comm_); // this session's communicator outside its runs
    ensure_rdm();
    if (rdms_.size() == 1)
        return rdms_[0];
    if (sa_rdm_.valid())
        return sa_rdm_;
    // Σ_i w_i RDM_i, root after root.
    const std::vector<double>& w = st_.psi.weights;
    sa_rdm_ = rdms_[0];
    using Field = std::vector<double> RdmResults::*;
    for (const Field f :
         {&RdmResults::dm1a, &RdmResults::dm1b, &RdmResults::dm2aa, &RdmResults::dm2ab, &RdmResults::dm2bb}) {
        std::vector<double>& out = sa_rdm_.*f;
        for (double& x : out)
            x *= w[0];
        for (std::size_t i = 1; i < rdms_.size(); ++i) {
            const std::vector<double>& in = rdms_[i].*f;
            for (std::size_t e = 0; e < out.size(); ++e)
                out[e] += w[i] * in[e];
        }
    }
    return sa_rdm_;
}

double Session::measure_s2_ovlp(const std::vector<double>& ab_ovlp, int root) {
    const RdmResults& r0 = rdms(root);
    const int K = st_.K;
    if (static_cast<int>(ab_ovlp.size()) != K * K)
        throw std::runtime_error("Session: ab_ovlp must be norb x norb");
    // Port of pyscf's fci.spin_op.spin_square_general with orthonormal α / β sets:
    // ovlpaa = ovlpbb = 1, ovlpab = W, ovlpba = Wᵀ.
    // The sums run in site order (o maps a site to its orbital), the order the chain measured in.
    const std::vector<int> o = site_map();
    const std::vector<double>&daa = r0.dm2aa, &dab = r0.dm2ab, &dbb = r0.dm2bb;
    auto at = [&](const std::vector<double>& g, int p, int q, int r, int s) {
        return g[((static_cast<std::size_t>(o[p]) * K + o[q]) * K + o[r]) * K + o[s]];
    };
    auto W = [&](int i, int j) { return ab_ovlp[static_cast<std::size_t>(o[i]) * K + o[j]]; };
    double na = 0.0, nb = 0.0;
    for (int p = 0; p < K; ++p) {
        na += r0.dm1a[static_cast<std::size_t>(o[p]) * K + o[p]];
        nb += r0.dm1b[static_cast<std::size_t>(o[p]) * K + o[p]];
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
