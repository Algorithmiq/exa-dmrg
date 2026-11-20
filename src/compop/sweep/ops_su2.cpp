#include "compop/sweep/ops_su2.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "compop/algebra/dotblocks.hpp"
#include "compop/backend/device.hpp"
#include "compop/backend/gpu_runtime.hpp"
#include "compop/backend/memory.hpp"
#include "compop/backend/transfer.hpp"
#include "compop/core/linalg.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/decimate/renorm_bs.hpp"
#include "compop/matvec/executor.hpp"
#include "compop/measure/abelian_view.hpp"
#include "compop/memory/planner.hpp"
#include "compop/memory/run_memory.hpp"
#include "compop/renorm/estimate.hpp"
#include "compop/renorm/grow_su2.hpp"
#include "compop/solver/bond_solve.hpp"
#include "compop/solver/davidson.hpp"
#include "compop/solver/davidson_host.hpp"
#include "compop/state/uncouple_su2.hpp"
#include "compop/sweep/bond_memory.hpp"
#include "compop/sweep/solver_internal.hpp"
#include "compop/sweep/sweep_prof.hpp"
#include "compop/util/cprof.hpp"
#include "compop/util/profiler.hpp"

namespace compop {
namespace {

// Adds the wall seconds of its scope to `acc` (null: nothing).
class WallTimer {
public:
    explicit WallTimer(double* acc) : acc_(acc), t0_(acc ? cprof_now() : 0.0) {}
    ~WallTimer() {
        if (acc_)
            *acc_ += cprof_now() - t0_;
    }
    WallTimer(const WallTimer&) = delete;
    WallTimer& operator=(const WallTimer&) = delete;

private:
    double* acc_;
    double t0_;
};

std::vector<double> flat(const DotBlockVec& v) {
    std::vector<double> out;
    for (const BlockVec& bv : v.blk)
        for (const BlockVec::Blk& b : bv.blocks)
            out.insert(out.end(), b.m.data().begin(), b.m.data().end());
    return out;
}

void unflat(DotBlockVec& v, const std::vector<double>& x) {
    std::size_t k = 0;
    for (BlockVec& bv : v.blk)
        for (BlockVec::Blk& b : bv.blocks)
            for (double& e : b.m.data())
                e = x[k++];
}

// The lowest eigenpair of the bond Hamiltonian by dense assembly (σ of every unit vector).
double ground(const CompH& h, DotBlockVec& psi, const Distribution& dist) {
    psi = canonical_psi_su2(h);
    const int dim = static_cast<int>(flat(psi).size());
    if (dim == 0)
        throw std::runtime_error("run_dmrg: the SU(2) target sector is empty at this bond");
    DenseMatrix H(dim, dim, 0.0);
    std::vector<double> e(static_cast<std::size_t>(dim), 0.0);
    for (int k = 0; k < dim; ++k) {
        std::fill(e.begin(), e.end(), 0.0);
        e[static_cast<std::size_t>(k)] = 1.0;
        unflat(psi, e);
        DotBlockVec sig = apply_su2(h, psi, dist);
        allreduce_dbv(sig, dist);
        const std::vector<double> col = flat(sig);
        for (int r = 0; r < dim; ++r)
            H(r, k) = col[static_cast<std::size_t>(r)];
    }
    std::vector<double> w(static_cast<std::size_t>(dim));
    DenseMatrix V;
    eigh(H, w, &V);
    int best = 0;
    for (int i = 1; i < dim; ++i)
        if (w[static_cast<std::size_t>(i)] < w[static_cast<std::size_t>(best)])
            best = i;
    for (int r = 0; r < dim; ++r)
        e[static_cast<std::size_t>(r)] = V(r, best);
    unflat(psi, e);
    return w[static_cast<std::size_t>(best)];
}

std::vector<int> externals_of(int K, const std::vector<int>& inside) {
    std::vector<int> out;
    for (int o = 0; o < K; ++o)
        if (std::find(inside.begin(), inside.end(), o) == inside.end())
            out.push_back(o);
    return out;
}

int sector_of(const std::vector<SecRange>& secs, const SZ& q) {
    for (int s = 0; s < static_cast<int>(secs.size()); ++s)
        if (secs[static_cast<std::size_t>(s)].q == q)
            return s;
    return -1;
}

// A block Hamiltonian's dense matrix over the block's multiplets (block-diagonal in the sectors).
DenseMatrix dense_h(const RenormBlock& Y) {
    return Y.H.to_dense(Y.secs, Y.dim(), Y.secs, Y.dim());
}

// A sector-pure dense isometry over the lossless coupled basis (rows = the identity isometry's
// multiplets, columns sector-contiguous) as a BlockC over the coupled entries.
BlockC blockc_from_columns(const BlockC& I, const DenseMatrix& Cd, const std::vector<SZ>& qn) {
    BlockC C = I;
    C.keptSecs.clear();
    // kept sectors from the columns' labels (the dominant row's label, columns are sector-pure)
    std::vector<int> col_sec; // column → old kept sector index (I.keptSecs)
    for (int c = 0; c < Cd.cols(); ++c) {
        int best = 0;
        for (int r = 1; r < Cd.rows(); ++r)
            if (std::fabs(Cd(r, c)) > std::fabs(Cd(best, c)))
                best = r;
        col_sec.push_back(sector_of(I.keptSecs, qn[static_cast<std::size_t>(best)]));
    }
    std::vector<std::vector<int>> cols(I.keptSecs.size());
    for (int c = 0; c < Cd.cols(); ++c)
        cols[static_cast<std::size_t>(col_sec[static_cast<std::size_t>(c)])].push_back(c);
    std::vector<int> newsec(I.keptSecs.size(), -1);
    int start = 0;
    for (int s = 0; s < static_cast<int>(I.keptSecs.size()); ++s) {
        if (cols[static_cast<std::size_t>(s)].empty())
            continue;
        newsec[static_cast<std::size_t>(s)] = static_cast<int>(C.keptSecs.size());
        C.keptSecs.push_back(SecRange{I.keptSecs[static_cast<std::size_t>(s)].q,
                                      start,
                                      static_cast<int>(cols[static_cast<std::size_t>(s)].size())});
        start += static_cast<int>(cols[static_cast<std::size_t>(s)].size());
    }
    C.keptDim = start;
    for (int a = 0; a < n_dot_states(); ++a) {
        BlockSparseOp& sl = C.slice[static_cast<std::size_t>(a)];
        BlockSparseOp out;
        for (int b = 0; b < sl.nblocks(); ++b) {
            const int s = sl.ket[static_cast<std::size_t>(b)];
            if (newsec[static_cast<std::size_t>(s)] < 0)
                continue;
            const DenseMatrix& e = sl.blk[static_cast<std::size_t>(b)]; // the identity's entry rows
            int off = -1;
            for (int c = 0; c < e.cols() && off < 0; ++c)
                if (e(0, c) == 1.0)
                    off = c;
            const int row0 = I.keptSecs[static_cast<std::size_t>(s)].start + off;
            const std::vector<int>& cs = cols[static_cast<std::size_t>(s)];
            DenseMatrix m(e.rows(), static_cast<int>(cs.size()), 0.0);
            for (int r = 0; r < e.rows(); ++r)
                for (int c = 0; c < static_cast<int>(cs.size()); ++c)
                    m(r, c) = Cd(row0 + r, cs[static_cast<std::size_t>(c)]);
            out.bra.push_back(sl.bra[static_cast<std::size_t>(b)]);
            out.ket.push_back(newsec[static_cast<std::size_t>(s)]);
            out.blk.push_back(std::move(m));
        }
        sl = std::move(out);
    }
    return C;
}

} // namespace

int su2_state_count(const RenormBlock& X) {
    int n = 0;
    for (const SecRange& s : X.secs)
        n += s.len * mult(s.q);
    return n;
}

Su2Ops::Su2Ops(const RunContext& ctx,
               const Integrals& ints,
               int K,
               SZ target,
               double ecore,
               int warmup_cap,
               bool dense,
               bool verbose,
               ChainStore& store)
    : SymmetryOps(ctx.sym),
      ctx_(ctx),
      ints_(ints),
      store_(store),
      K_(K),
      target_(target),
      ecore_(ecore),
      cap_(warmup_cap),
      gpu_(ctx.dev.gpu),
      dense_(dense),
      verbose_(verbose),
      // A device run builds each bond's complementary factors as shells the device forms (no host
      // materialization); such a Hamiltonian has no host fallback.
      device_forming_(ctx.dev.gpu && gpu_available() && !dense),
      dist_(ctx.dist) {
    formpq_pout_.set_mem_tag(MemTag::FormedPQ); // the forming's outputs; its sources are BondCtx
    formpq_qout_.set_mem_tag(MemTag::FormedPQ);
    std::vector<int> all(K);
    for (int q = 0; q < K; ++q)
        all[static_cast<std::size_t>(q)] = q;
    vac_ = init_vacuum_block(all);
}

SweepCaps Su2Ops::caps() const {
    return sweep_caps(SymMode::SU2);
}

void Su2Ops::free_l(int k) {
    if (k >= 0 && k < K_)
        store_.free_l(k);
}

void Su2Ops::free_r(int k) {
    if (k >= 0 && k < K_)
        store_.free_r(k);
}

void Su2Ops::save_block(bool sys, int k) {
    if (sys)
        save_l(k);
    else
        save_r(k);
}

void Su2Ops::free_block(bool sys, int k) {
    if (sys)
        free_l(k);
    else
        free_r(k);
}

void Su2Ops::form_block_pq(const RenormBlock& X, const std::vector<int>& ext) {
    if (X.e.orbs.empty() || ext.empty())
        return;
    if (device_forming_) {
        // The A^k/B^k this rank owns, uploaded once for both formings: the only sources they stack.
        std::vector<OperandHandle> cb;
        for (const OpStore<std::array<int, 4>>* S : {&X.A, &X.B})
            for (const auto& kv : S->m) {
                if (kv.second.shell() || dist_.pair_key_owner(kv.first) != dist_.rank())
                    continue;
                for (int x = 0; x < kv.second.nblocks(); ++x)
                    cb.push_back({kv.second.blk[static_cast<std::size_t>(x)].data().data(),
                                  static_cast<long>(kv.second.blk[static_cast<std::size_t>(x)].data().size()),
                                  false,
                                  operand_id(kv.second, x)});
            }
        formpq_ctx_.add(cb);
        formpq_P_ = form_comp_P_gpu(X, ints_, ext, &formpq_ctx_, &formpq_pout_, dist_);
        formpq_Q_ = form_comp_Q_gpu(X, ints_, ext, &formpq_ctx_, &formpq_qout_, dist_);
        // the matvec's context chain: Q' → P' → the sources
        formpq_pout_.set_parent(&formpq_ctx_);
        formpq_qout_.set_parent(&formpq_pout_);
        // The forming's transient scratch can reach many GB at a CN bond (the comp side is the long
        // block there): only a comp-S-sized cache stays for the rest of the build.
        gpu_region_scratch_trim(std::size_t(4) << 30);
    }
    else {
        formpq_P_ = form_comp_P(X, ints_, ext);
        formpq_Q_ = form_comp_Q(X, ints_, ext);
    }
    // the operators carry the block's identity (a resident one has it already)
    for (const auto& [store, fam] : {std::pair{&formpq_P_, Fam::P}, std::pair{&formpq_Q_, Fam::Q}})
        for (auto& [key, op] : store->m)
            if (!op.id.named())
                op.id.set(make_op_id(X.id, fam, kViewPlain, key[0], key[1], key[2], key[3]));
}

void Su2Ops::release() {
    cur_.reset(); // its terms read the formed operators
    formpq_P_.m.clear();
    formpq_Q_.m.clear();
    formpq_ctx_.release_buffer();
    formpq_pout_.release_buffer();
    formpq_qout_.release_buffer();
}

RenormBlock Su2Ops::grow_to(const RenormBlock& X,
                            int p,
                            const std::vector<int>& orbs_after,
                            bool sys,
                            const BlockC* C,
                            const std::function<void()>& release_source) const {
    const std::vector<int> ext = externals_of(K_, orbs_after);
    BlockC lossless;
    if (!C) {
        lossless = blockc_identity_su2(couple(X.secs, X.dim(), sys), X.secs);
        C = &lossless;
    }
    // P'/Q' are never stored; the consumers form them from A^k/B^k on demand. The grown A/B stay
    // on the host (no device stash). The device grow distributes them and S' over the ranks, which
    // only the device-formed bond reads that way: the dense reference grows on the host.
    if (device_forming_) {
        GrowAb ab;
        ab.stash_cap = 0;
        return sys ? grow_renorm_bs_gpu(X, p, ints_, ext, *C, nullptr, nullptr, release_source, false, nullptr, ab)
                   : grow_renorm_left_bs_gpu(X,
                                             p,
                                             ints_,
                                             ext,
                                             *C,
                                             nullptr,
                                             nullptr,
                                             release_source,
                                             false,
                                             nullptr,
                                             ab);
    }
    return sys ? grow_renorm_bs(X, p, ints_, ext, *C, /*form_pq=*/false)
               : grow_renorm_left_bs(X, p, ints_, ext, *C, /*form_pq=*/false);
}

void Su2Ops::init_ends() {
    store_.Lblk[0] = init_renorm_block(0, ints_, externals_of(K_, {0}));
    save_l(0);
    store_.Rblk[static_cast<std::size_t>(K_ - 1)] = init_renorm_block(K_ - 1, ints_, externals_of(K_, {K_ - 1}), 'R');
    save_r(K_ - 1);
}

// A step whose lossless block would exceed the cap is truncated to the block Hamiltonian's
// low-energy multiplets, chosen round-robin over the particle numbers around the proportional
// filling (the U(1) warm-up's rule). Only the lossless block's basis and Hamiltonian choose the kept
// multiplets, so a step that truncates grows that block's H alone and the full store once, through
// the chosen isometry.
void Su2Ops::warm_env(int k, const BlockC* given) {
    std::vector<int> orbs;
    for (int q = k; q < K_; ++q)
        orbs.push_back(q);
    const RenormBlock& X = ensure_r(k + 1);
    RenormBlock& Y = store_.Rblk[static_cast<std::size_t>(k)];
    // The step's phases are timed into the sweep's timers, as the Abelian warm-up's are.
    SweepTimers& tim = ctx_.prof.tim;
    const bool prof = ctx_.prof.on();
    if (given) {
        WallTimer _tg(prof ? &tim.grow : nullptr);
        Y = grow_to(X, k, orbs, false, given);
        store_.CenvBc[static_cast<std::size_t>(k)] = *given;
        return;
    }
    const BlockC lossless = blockc_identity_su2(couple(X.secs, X.dim(), false), X.secs);
    if (lossless.keptDim <= cap_) {
        WallTimer _tg(prof ? &tim.grow : nullptr);
        Y = grow_to(X, k, orbs, false, &lossless);
        store_.CenvBc[static_cast<std::size_t>(k)] = lossless;
        return;
    }
    const RenormBlock full = [&] {
        WallTimer _tg(prof ? &tim.grow : nullptr);
        return grow_h_only(X, k, ints_, lossless, /*sysSide=*/false, gpu_);
    }();
    const int n_target = static_cast<int>(std::lround(double(target_.n) * orbs.size() / K_));
    // the rest of the chain (K − |block| orbitals) carries at most one unpaired electron per
    // orbital, so a block spin beyond 2S_target + that count can never couple to the target
    const int two_s_cap = target_.two_sz + (K_ - static_cast<int>(orbs.size()));
    const BlockC C = [&] {
        WallTimer _td(prof ? &tim.decimate : nullptr);
        const DenseMatrix Cd = lowest_h_eigvecs(dense_h(full), cap_, full.qn, n_target, two_s_cap);
        const CoupledBasis cb = couple(X.secs, X.dim(), false);
        return blockc_from_columns(blockc_identity_su2(cb, X.secs), Cd, full.qn);
    }();
    if (verbose_) { // the kept multiplets per (N, 2S) — the seed's sector coverage
        std::string cov;
        char buf[48];
        for (const SecRange& s : C.keptSecs) {
            std::snprintf(buf, sizeof buf, " (%d,%d):%d", s.q.n, s.q.two_sz, s.len);
            cov += buf;
        }
        std::fprintf(stderr,
                     "[su2] warm-up %s block of %zu orbitals: %d of %d multiplets kept, n_target %d, sectors%s\n",
                     "env",
                     orbs.size(),
                     C.keptDim,
                     full.dim(),
                     n_target,
                     cov.c_str());
    }
    WallTimer _tg(prof ? &tim.grow : nullptr);
    Y = grow_to(X, k, orbs, false, &C);
    store_.CenvBc[static_cast<std::size_t>(k)] = C;
}

bool Su2Ops::warmup(const StartState& start, const WarmupStep& step) {
    if (start.kind == StartKind::Resume)
        return false;
    init_ends();
    CProfScope _tw("su2/warmup");
    const auto fits = [](const BlockC& C, bool sys, const RenormBlock& X, int k) {
        if (C.empty() || C.sysSide != sys || C.blockDim != X.dim())
            throw std::runtime_error("run_dmrg: the trial chain's isometry at site " + std::to_string(k)
                                     + " does not fit the rebuilt block");
    };
    if (start.trial_sys()) {
        // The system chain's blocks, rebuilt through its isometries; the run starts backward.
        for (int k = 1; k <= K_ - 3; ++k) {
            const BlockC C = store_.isometry(/*sys=*/true, k);
            fits(C, true, ensure_l(k - 1), k);
            warm_sys(k, C);
            if (step)
                step(ensure_l(k - 1), store_.Lblk[static_cast<std::size_t>(k)]);
            save_l(k);
            free_l(k - 1);
            store_.save_free_cs(k); // the backward prediction reloads it
        }
        free_r(K_ - 1); // loaded on demand at backward bond K-3
        free_l(K_ - 3); // the last warm-up block, on disk; the sweep loads L blocks on demand
        return true;
    }
    for (int k = K_ - 2; k >= 1; --k) {
        if (start.trial()) {
            const BlockC C = store_.isometry(/*sys=*/false, k);
            fits(C, false, ensure_r(k + 1), k);
            warm_env(k, &C);
        }
        else {
            warm_env(k, nullptr);
        }
        if (step)
            step(ensure_r(k + 1), store_.Rblk[static_cast<std::size_t>(k)]);
        save_r(k);
        free_r(k + 1);          // the sweep reloads it when it gets there
        store_.save_free_ce(k); // the forward prediction reloads it
    }
    free_l(0); // loaded on demand at forward bond 1
    free_r(1); // the last warm-up block, on disk; the sweep loads R blocks on demand
    return true;
}

void Su2Ops::warm_sys(int k, const BlockC& C) {
    std::vector<int> orbs;
    for (int q = 0; q <= k; ++q)
        orbs.push_back(q);
    WallTimer _tg(ctx_.prof.on() ? &ctx_.prof.tim.grow : nullptr);
    store_.Lblk[static_cast<std::size_t>(k)] = grow_to(ensure_l(k - 1), k, orbs, true, &C);
    store_.CsysBc[static_cast<std::size_t>(k)] = C;
}

void Su2Ops::shape_of(int b, const StateBlock& psi, BondShape& s) {
    if (psi.empty())
        throw std::runtime_error("run_dmrg: frozen measurement transport lost the state");
    s = shape(b, 0);
}

// The blocks' sectors; their operator fill is not looked at, so the estimates count every allowed
// pair.
BondShape Su2Ops::shape(int b, int grow_dir) {
    BlockShape Ls, Rs;
    Ls.side = 'L';
    Rs.side = 'R';
    for (int q = 0; q < b; ++q)
        Ls.orbs.push_back(q);
    for (int q = b + 2; q < K_; ++q)
        Rs.orbs.push_back(q);
    Ls.secs = left_of(b).secs;
    Rs.secs = right_of(b).secs;
    return bond_shape(b, K_, std::move(Ls), std::move(Rs), target_, dist_.size(), grow_dir);
}

void Su2Ops::measure(int b, const StateBlock& psi, const BlockC* cs, const BondVisitor& visit) {
    const bool prof = ctx_.prof.on();
    const double m0 = prof ? cprof_now() : 0.0;
    {
        CProfScope _tu("su2/uncouple+measure");
        ctx_.mem.phase(MemPhase::Measure);
        const RenormBlock& L = left_of(b);
        const RenormBlock& R = right_of(b);
        const AbelianBond ab =
            abelian_view(psi, couple(L.secs, L.dim(), /*sysSide=*/true), couple(R.secs, R.dim(), false), L, R, target_);
        // The isometry the bond's L block grows through, over the uncoupled bases: the identity at
        // the chain end.
        BlockC ucs;
        if (visit.needs().isometry && b <= K_ - 3)
            ucs = uncouple(cs ? *cs : edge_isometry(/*sys=*/true));
        visit_abelian(ctx_, visit, ab, b, ucs.empty() ? nullptr : &ucs);
    }
    if (b <= K_ - 3)
        free_r(b + 2); // deferred from the post-solve point
    if (prof)
        ctx_.prof.tim.measure += cprof_now() - m0;
}

void Su2Ops::begin_bond() {
    forecast_.clear();
    ctx_.mem.set_bond_forecast(nullptr);
    ctx_.mem.clear_solve_plan();
}

void Su2Ops::build(int b, int grow_dir, BondShape& s) {
    WallTimer _tb(ctx_.prof.on() ? &ctx_.prof.tim.build : nullptr);
    grow_dir_ = grow_dir;
    if (gpu_) {
        // What the previous bond left goes before this bond's build: its grow's executor pool and
        // its matvec pool.
        Su2BondIn in;
        in.staging_pinned = mem_ledger_get(MemTag::Staging, MemKind::Pinned).now;
        in.carry_exec = mem_ledger_get(MemTag::ExecPool, MemKind::Device).now;
        in.carry_op = mem_ledger_get(MemTag::OpPool, MemKind::Device).now;
        in.carry_work = mem_ledger_get(MemTag::MatvecWork, MemKind::Device).now;
        in.carry_window = mem_ledger_get(MemTag::FormWindow, MemKind::Device).now;
        in.dense = mem_ledger_get(MemTag::Dense, MemKind::Device).now;
        forecast_su2_bond(in, forecast_);
        ctx_.mem.set_bond_forecast(&forecast_);
        gpu_res_release_buffers();
        gpu_bs_release_matvec_buffers();
    }
    const bool sys_normal = sys_normal_at(b, K_);
    // The complementary half's block-level P'/Q', formed from the owned A^k/B^k for the orbitals of
    // the other half (the normal half needs none). The block itself is not changed: a pending save
    // of it may read it meanwhile.
    {
        CProfScope _f("build/formPQ");
        ctx_.mem.phase(MemPhase::FormPQ);
        formpq_ctx_.reset();
        formpq_pout_.reset();
        formpq_qout_.reset();
        formpq_P_.m.clear();
        formpq_Q_.m.clear();
        if (sys_normal && b != K_ - 2)
            form_block_pq(ensure_r(b + 2), complement_orbs(K_, b + 1, K_ - 1));
        else if (!sys_normal && b != 0)
            form_block_pq(ensure_l(b - 1), complement_orbs(K_, 0, b));
    }
    const RenormBlock& Lb = left_of(b);
    const RenormBlock& Rb = right_of(b);
    // The S' of both halves on the device: owner-partial from the owned sources, completed in slabs,
    // this rank's keys downloaded.
    SU2Formed fs;
    fs.P = &formpq_P_;
    fs.Q = &formpq_Q_;
    if (device_forming_) {
        CProfScope _s("build/compS-form-gpu");
        ctx_.mem.phase(MemPhase::CompS);
        std::vector<int> sysExt = {b + 1};
        for (int o : Rb.e.orbs)
            sysExt.push_back(o);
        std::vector<int> envExt = Lb.e.orbs;
        envExt.push_back(b);
        fs.s = true;
        fs.s_sys = comp_S_facs_su2_gpu_reduced(Lb, b, ints_, sysExt, /*sysSide=*/true, &formpq_ctx_, dist_);
        fs.s_env = comp_S_facs_su2_gpu_reduced(Rb, b + 1, ints_, envExt, /*sysSide=*/false, &formpq_ctx_, dist_);
    }
    ctx_.mem.phase(MemPhase::Matvec);
    {
        CProfScope _t("su2/build_heff");
        cur_ = std::make_unique<CompMatvec>();
        cur_->build(build_comp_su2(Lb, b, Rb, b + 1, ints_, target_, sys_normal, device_forming_, dist_, &fs), dist_);
        cur_->set_op_ctx(device_forming_ ? &formpq_qout_ : nullptr);
    }
    s = shape(b, grow_dir);
    if (ctx_.prof.on()) // the sweep's block-store peaks
        store_peaks_note(ctx_.prof.store, left_of(b), right_of(b));
}

std::vector<double> Su2Ops::solve(int b, StateBlock& psi) {
    fit_roots(psi, weights());
    return solve_roots(b, psi);
}

std::vector<double> Su2Ops::solve_roots(int /*b*/, StateBlock& roots) {
    WallTimer _tm(ctx_.prof.on() ? &ctx_.prof.tim.mv : nullptr);
    CProfScope _t("su2/solve");
    CompMatvec& mv = *cur_;
    const CompH& h = mv.h;
    const int k = roots.nroots();
    std::vector<DotBlockVec> transported(static_cast<std::size_t>(k));
    for (int i = 0; i < k; ++i) {
        transported[static_cast<std::size_t>(i)] = std::move(roots.root(i));
        roots.root(i) = DotBlockVec();
    }
    if (dense_) {
        if (k > 1)
            throw std::logic_error("run_dmrg: the dense SU(2) test solve holds one root");
        return {ground(h, roots.root(0), dist_) + ecore_};
    }
    const DotBlockVec diag = [&] {
        CProfScope _d("mv/diagonal");
        return mv.diagonal();
    }();
    if (ctx_.mem.bond_forecast() == &forecast_)
        forecast_davidson(std::max(ctx_.cfg.dav_maxdim, dav_min_subspace(k)),
                          static_cast<int>(diag.stored()),
                          dist_.size(),
                          forecast_,
                          k,
                          k);
    const DotBlockVec canonical = canonical_psi_su2(h);
    for (int i = 0; i < k; ++i) {
        roots.root(i) = std::move(transported[static_cast<std::size_t>(i)]);
        match_guess(roots.root(i), canonical);
    }
    if (canonical.empty()) // the target sector is unreachable at this bond: the sentinel, no solve
        return std::vector<double>(static_cast<std::size_t>(k), 1e18);
    // Above one rank the terms are distributed: each rank's application and diagonal are partials
    // the Davidson completes, its converged state is the same on every rank and rank 0's energy is
    // made authoritative, so every rank decimates and grows bit-identical blocks.
    mv.set_device(gpu_ && gpu_available());
    BondSolveOptions so;
    so.rtol = rtol_;
    so.attempt_device = gpu_;
    if (!h.comp_forms.empty())
        so.host_refusal = "run_dmrg: the SU(2) device bond solve is unavailable and the bond's operators are "
                          "device-formed — rerun on the host (gpu=False)";
    so.device_scope = "su2/solve/davidson";
    so.host_scope = "su2/solve/davidson-host";
    so.mem = gpu_ ? &ctx_.mem : nullptr;
    const BondSolveResult solved = bond_solve(mv, diag, roots, dist_, so);
    // a bond that does not grow keeps its matvec pool until the next bond's build
    if (ctx_.mem.bond_forecast() == &forecast_ && grow_dir_ == 0)
        for (MemTag t : {MemTag::OpPool, MemTag::MatvecWork, MemTag::FormWindow})
            forecast_.extend(t, MemPhase::Matvec, MemPhase::Predict);
    ctx_.prof.bond_iterations = solved.iterations;
    theta_next_ = solved.theta_next + ecore_;
    std::vector<double> e = solved.energies;
    for (double& x : e)
        x += ecore_;
    return e;
}

// The shared decimation over the coupled basis of the block's sectors. Noise is refused (caps).
BlockC Su2Ops::decimate(int /*b*/,
                        bool sys,
                        const StateBlock& psi,
                        const BondShape& s,
                        int M,
                        double* dw,
                        double /*lam*/,
                        double rank_tol) {
    const std::vector<SecRange>& secs = sys ? s.L.secs : s.R.secs;
    if (ctx_.mem.bond_forecast() == &forecast_) { // the density build's device batch, root by root
        std::size_t dense = 0;
        for (const DotBlockVec& r : psi.roots)
            dense += rho_dense_doubles(r, secs, sys);
        forecast_.add(MemTag::Dense, dense * sizeof(double), MemPhase::Decimate, MemPhase::Decimate, MemFigure::Exact);
    }
    return sys ? decimate_sys_bs(psi, secs, M, dw, nullptr, rank_tol)
               : decimate_env_bs(psi, secs, M, dw, nullptr, rank_tol);
}

// Out of core the source block is on the pager: it leaves host memory as soon as the device holds
// its operators, so it and the grown block do not coexist on the host; its device copies, which the
// rest of the grow reads, keep their keys. The caller writes the grown block through (save_block).
void Su2Ops::grow(int b, bool sys, const BlockC& C) {
    if (ctx_.mem.bond_forecast() == &forecast_) { // the grow's sets, before it allocates them
        const RenormBlock& X = sys ? left_of(b) : right_of(b);
        std::size_t iso = 0; // the isometry, and the source's identity and parity per sector
        for (const BlockSparseOp& o : C.slice)
            iso += o.velems();
        for (const SecRange& r : X.secs)
            iso += 2 * static_cast<std::size_t>(r.len) * static_cast<std::size_t>(r.len);
        std::size_t sh_slots = 0; // above one rank: the S/H completion's two slab slots
        if (dist_.distributed()) {
            BlockShape Y;
            Y.secs = C.keptSecs;
            long slab = 0;
            const std::vector<int> ext = sys ? complement_orbs(K_, 0, b) : complement_orbs(K_, b + 1, K_ - 1);
            for (long s : estimate_sh_slabs(Y, ext, std::max(ctx_.mem.comps_slab_budget(), 1L)))
                slab = std::max(slab, s);
            sh_slots = 2 * std::max(gpu_region_scratch_hwm_bytes(), static_cast<std::size_t>(slab) * sizeof(double));
        }
        forecast_su2_grow(renorm_doubles(X).total(),
                          iso,
                          plan_grow_res_budget(PlannerKnobs::of(ctx_.cfg)),
                          sh_slots,
                          forecast_);
    }
    std::vector<int> orbs;
    if (sys) {
        for (int q = 0; q <= b; ++q)
            orbs.push_back(q);
        RenormBlock Y = grow_to(left_of(b), b, orbs, true, &C, [&] {
            if (b >= 1)
                store_.free_l(b - 1);
        });
        store_.Lblk[static_cast<std::size_t>(b)] = std::move(Y);
        if (&C != &store_.CsysBc[static_cast<std::size_t>(b)])
            store_.CsysBc[static_cast<std::size_t>(b)] = C;
    }
    else {
        for (int q = b + 1; q < K_; ++q)
            orbs.push_back(q);
        RenormBlock Y = grow_to(right_of(b), b + 1, orbs, false, &C, [&] {
            if (b + 2 < K_)
                store_.free_r(b + 2);
        });
        store_.Rblk[static_cast<std::size_t>(b + 1)] = std::move(Y);
        if (&C != &store_.CenvBc[static_cast<std::size_t>(b + 1)])
            store_.CenvBc[static_cast<std::size_t>(b + 1)] = C;
    }
}

// The shared prediction: the bases come from the isometries, the dot's recoupling from the rules.
StateBlock Su2Ops::predict(int /*b*/, bool fwd, const StateBlock& psi, const BlockC& cs, const BlockC& ce) {
    return fwd ? predict_forward_bs(rules(), psi, cs, ce, target_) : predict_backward_bs(rules(), psi, cs, ce, target_);
}

// The identity of the vacuum block extended by the centre site: the isometry of the untruncated
// single-site block at a chain end.
BlockC Su2Ops::edge_isometry(bool sys) const {
    return blockc_identity_su2(couple(vac_.secs, vac_.dim(), sys), vac_.secs);
}

double Su2Ops::guess_energy(int b, bool fwd, const DotBlockVec& g) {
    const int c1 = fwd ? b + 1 : b - 1;
    const bool nc = sys_normal_at(c1, K_);
    const CompH hg = fwd ? build_comp_su2(ensure_l(b), c1, right_of(c1), c1 + 1, ints_, target_, nc, false, dist_)
                         : build_comp_su2(left_of(c1), c1, ensure_r(b + 1), b, ints_, target_, nc, false, dist_);
    const DotBlockVec gc = match_structure(g, canonical_psi_su2(hg));
    const double nn = dot(gc, gc);
    DotBlockVec hgg = apply_su2(hg, gc, dist_);
    allreduce_dbv(hgg, dist_);
    return dot(gc, hgg) / nn + ecore_;
}

} // namespace compop
