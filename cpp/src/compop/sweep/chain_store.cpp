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

#include "compop/sweep/chain_store.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

#include "compop/backend/memory.hpp" // MemTag
#include "compop/comm/mpi.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/matvec/executor.hpp" // gpu_bs_dop_slot_doubles
#include "compop/memory/query.hpp"
#include "compop/memory/run_memory.hpp"
#include "compop/store/serialize.hpp" // write/read_dotblockvec — the warm starts rank 0 hands to the others
#include "compop/util/cprof.hpp"
#include "compop/util/run_context.hpp"

namespace compop {

namespace {
double steady_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
} // namespace

ChainStore::ChainStore(const RunContext& ctx,
                       int K,
                       const RunOptions& opts,
                       RetainedState* adopt,
                       std::vector<double> weights)
    : Lblk(K),
      Rblk(K),
      CsysBc(K),
      CenvBc(K),
      guessF(K),
      guessB(K),
      ctx_(ctx),
      K_(K),
      weights_(std::move(weights)),
      use_ooc_(opts.ooc),
      ab_off_(opts.ooc && opts.gpu && opts.cfg.ab_offload != 0),
      ab_device_(ab_off_ && cd_device_mode(ctx.cfg, ctx.comm.size)),
      prof_(ctx.prof.on()),
      tim_(ctx.prof.tim),
      shape_l_(K),
      shape_r_(K) {
    if (use_ooc_) {
        if (adopt) {
            pager = std::move(adopt->pager);
            ooc = std::move(adopt->ooc);
        }
        else {
            pager = std::make_unique<BlockPager>(opts.scratch_dir.empty() ? ooc_scratch_root() : opts.scratch_dir,
                                                 ctx.sym.kind);
            pager->share_root_entries();
            ooc = std::make_unique<AsyncOoc>(*pager);
        }
        pager->set_ab_fp32(ctx.cfg.ab_spill_fp32 != 0);
    }
    if (ab_off_) {
        abw = std::make_unique<AbWriter>(*pager);
        if (ctx.cfg.ab_prefetch_bytes != 0)
            abp = std::make_unique<AbPrefetch>(*pager, *abw);
        if (ctx.comm.root())
            std::fprintf(stderr, "[compop] A/B host-offload: ON (stubs + pager spill)\n");
    }
    // Frozen-side A/B device window: the solve bond's non-stash side is hydrated disk->device
    // instead of disk->host, so the host store keeps its stubs, and every consumer (P/Q forming,
    // comp-S forming, the matvec plan) references one resident copy through the run's region
    // fallback instead of re-staging the share per call.
    ab_ctx_.set_mem_tag(MemTag::AbRegion);
    compop_ab_ctx_set(&ab_ctx_);
    if (ab_device_ && ctx.comm.root())
        std::fprintf(stderr, "[compop] A/B device window: ON\n");
}

void ChainStore::enable_ooc(const std::string& scratch_dir) {
    if (use_ooc_)
        return;
    pager = std::make_unique<BlockPager>(scratch_dir.empty() ? ooc_scratch_root() : scratch_dir, ctx_.sym.kind);
    pager->share_root_entries();
    ooc = std::make_unique<AsyncOoc>(*pager);
    use_ooc_ = true;
    // what the run holds so far goes to the pager, as an out-of-core run would have left it
    for (int i = 0; i < K_; ++i) {
        if (Lblk[i].dim() > 0)
            ooc->save('L', i, Lblk[i]);
        if (Rblk[i].dim() > 0)
            ooc->save('R', i, Rblk[i]);
    }
    for (int i = 0; i < K_; ++i) {
        if (Lblk[i].dim() > 0)
            free_l(i);
        if (Rblk[i].dim() > 0)
            free_r(i);
        if (!CsysBc[i].empty())
            save_free_cs(i);
        if (!CenvBc[i].empty())
            save_free_ce(i);
        if (!guessF[i].empty())
            save_free_warm(true, i);
        if (!guessB[i].empty())
            save_free_warm(false, i);
    }
}

ChainStore::~ChainStore() {
    wait_part_save(); // records an error, never throws
    wait_iso_save();
    compop_ab_ctx_set(nullptr);
}

namespace {
// The entry name of a part of a warm start: P and the direction of the whole entry's tag (Gf → Pf).
std::string part_name(const std::string& tag) {
    return "P" + tag.substr(1);
}
// The entry of root i under a tag.
std::string root_name(const std::string& tag, int i) {
    return i == 0 ? tag : tag + ("r" + std::to_string(i));
}
} // namespace

void ChainStore::take_bg(std::future<void>& f) {
    if (!f.valid())
        return;
    try {
        f.get();
    }
    catch (const std::exception& e) {
        if (bg_error_.empty())
            bg_error_ = e.what();
    }
}

void ChainStore::bg_vote() {
    int ok = bg_error_.empty() ? 1 : 0;
    if (ctx_.comm.size > 1)
        compop_allreduce_min(ok, ctx_.comm);
    if (!ok)
        throw std::runtime_error("a background write of the out-of-core store failed"
                                 + (bg_error_.empty() ? std::string(" on another rank") : ": " + bg_error_));
}

void ChainStore::wait_part_save() {
    take_bg(part_save_);
}

void ChainStore::save_part(const char* tag, int b, StateBlock&& v) {
    wait_part_save();
    if (ctx_.comm.root())
        for (int i = 0; i < kMaxRoots; ++i)
            if (pager->has(root_name(tag, i), b))
                pager->remove(root_name(tag, i), b);
    const BlockPager* pg = pager.get();
    part_save_ = std::async(std::launch::async, [pg, name = part_name(tag), b, s = std::move(v)] {
        for (int i = 0; i < s.nroots(); ++i)
            pg->save_dotvec(root_name(name, i), b, s.root(i));
        for (int i = s.nroots(); i < kMaxRoots; ++i)
            if (pg->has(root_name(name, i), b))
                pg->remove(root_name(name, i), b);
    });
}

void ChainStore::adopt_chains(RetainedState& keep, bool trial, bool sys) {
    // Stale entries are overwritten before any read, exactly as in a continuing multi-sweep run.
    if (!trial) { // same Hamiltonian: blocks and both chains carry over
        Lblk = std::move(keep.Lblk);
        Rblk = std::move(keep.Rblk);
        CsysBc = std::move(keep.CsysBc);
    }
    else {
        // These were renormalized against the previous Hamiltonian, so keeping them would mix two
        // Hamiltonians into one energy. Released here, not at the handoff, so the rebuild never
        // holds two chains at once. The other side's chain stays empty: sweep 0 builds it as a
        // fresh run does.
        keep.Lblk.clear();
        keep.Rblk.clear();
        if (sys) {
            CsysBc = std::move(keep.CsysBc);
            keep.CenvBc.clear();
        }
        else {
            keep.CsysBc.clear();
        }
    }
    if (!sys)
        CenvBc = std::move(keep.CenvBc);
    for (int i = 0; i < K_; ++i) {
        if (Lblk[i].dim() > 0)
            shape_l_[i] = block_shape(ctx_.sym, Lblk[i], 'L');
        if (Rblk[i].dim() > 0)
            shape_r_[i] = block_shape(ctx_.sym, Rblk[i], 'R');
    }
}

void ChainStore::adopt_warm(RetainedState& keep) {
    if (use_ooc_ || static_cast<int>(keep.guessF.size()) != K_)
        return;
    guessF = std::move(keep.guessF);
    guessB = std::move(keep.guessB);
    for (std::vector<StateBlock>* g : {&guessF, &guessB})
        for (StateBlock& s : *g)
            if (!s.roots.empty())
                fit_roots(s, weights_);
}

RenormBlock& ChainStore::ensure_l(int i) {
    if (use_ooc_ && Lblk[i].dim() == 0)
        Lblk[i] = ooc->ensure('L', i);
    return Lblk[i];
}

RenormBlock& ChainStore::ensure_r(int i) {
    if (use_ooc_ && Rblk[i].dim() == 0)
        Rblk[i] = ooc->ensure('R', i);
    return Rblk[i];
}

void ChainStore::save_l(int i) {
    shape_l_[i] = block_shape(ctx_.sym, Lblk[i], 'L');
    if (use_ooc_)
        ooc->save('L', i, Lblk[i]);
}

void ChainStore::save_r(int i) {
    shape_r_[i] = block_shape(ctx_.sym, Rblk[i], 'R');
    if (use_ooc_)
        ooc->save('R', i, Rblk[i]);
}

const BlockShape& ChainStore::shape(char side, int i) const {
    return (side == 'L' ? shape_l_ : shape_r_)[static_cast<std::size_t>(i)];
}

void ChainStore::free_l(int i) {
    if (!use_ooc_)
        return;
    ooc->wait_saved('L', i);
    Lblk[i] = RenormBlock();
}

void ChainStore::free_r(int i) {
    if (!use_ooc_)
        return;
    ooc->wait_saved('R', i);
    Rblk[i] = RenormBlock();
}

void ChainStore::drop(char side, int i) {
    // A block of the opposite side is read by one bond of a half (the solve's environment or
    // system block), and the half that follows grows that side anew.
    if (!use_ooc_ || (side == 'L' && i <= 0) || (side == 'R' && i >= K_ - 1))
        return;
    ooc->wait_saved(side, i);
    if (abw)
        abw->wait(side, i);
    pager->remove(side, i);
}

void ChainStore::wait_iso_save() {
    take_bg(iso_save_);
    iso_save_b_ = -1;
}

// The write of one isometry, in the background with Config::iso_async (it takes c over).
void ChainStore::save_iso(const char* tag, int b, BlockC& c) {
    const double t = prof_ ? steady_now() : 0;
    wait_iso_save();
    if (ctx_.cfg.iso_async != 0) {
        const BlockPager* pg = pager.get();
        iso_save_tag_ = tag;
        iso_save_b_ = b;
        iso_save_ = std::async(std::launch::async,
                               [pg, tag = std::string(tag), b, iso = std::move(c)] { pg->save_blockc(tag, b, iso); });
    }
    else {
        pager->save_blockc(tag, b, c);
    }
    if (prof_ && sweep_phase_)
        tim_.ooc_save += steady_now() - t;
    c = BlockC();
}

void ChainStore::iso_saves_done() {
    if (!use_ooc_)
        return;
    CProfScope _w("ooc/iso-wait");
    wait_iso_save();
    bg_vote(); // also the rendezvous after which every rank's writes are on disk
}

void ChainStore::save_free_cs(int b) {
    if (!use_ooc_)
        return;
    if (iso_ahead_.valid() && iso_ahead_sys_ && iso_ahead_b_ == b)
        iso_ahead_.wait(); // a read ahead of this file finishes before it is rewritten
    save_iso("Cs", b, CsysBc[b]);
}

void ChainStore::save_free_ce(int b) {
    if (!use_ooc_)
        return;
    if (iso_ahead_.valid() && !iso_ahead_sys_ && iso_ahead_b_ == b)
        iso_ahead_.wait(); // a read ahead of this file finishes before it is rewritten
    save_iso("Ce", b, CenvBc[b]);
}

void ChainStore::prefetch_iso(bool sys, int b) {
    if (!use_ooc_)
        return;
    if (iso_save_b_ == b && iso_save_tag_ == (sys ? "Cs" : "Ce"))
        wait_iso_save(); // the file is still being written
    if (iso_ahead_.valid())
        iso_ahead_.wait(); // one read at a time
    iso_ahead_sys_ = sys;
    iso_ahead_b_ = b;
    const BlockPager* pg = pager.get();
    const std::string tag = sys ? "Cs" : "Ce";
    iso_ahead_ =
        std::async(std::launch::async, [pg, tag, b] { return pg->has(tag, b) ? pg->load_blockc(tag, b) : BlockC(); });
}

BlockC ChainStore::take_iso(bool sys, int b) {
    if (iso_save_b_ == b && iso_save_tag_ == (sys ? "Cs" : "Ce"))
        wait_iso_save(); // the file is still being written
    if (iso_ahead_.valid() && iso_ahead_sys_ == sys && iso_ahead_b_ == b) {
        iso_ahead_b_ = -1;
        return iso_ahead_.get();
    }
    if (iso_ahead_.valid())
        iso_ahead_.wait(); // a stale read ahead finishes before the pager is used here
    const std::string tag = sys ? "Cs" : "Ce";
    return pager->has(tag, b) ? pager->load_blockc(tag, b) : BlockC();
}

BlockC ChainStore::load_ce(int b) {
    const double t = prof_ ? steady_now() : 0;
    BlockC c = take_iso(false, b);
    if (prof_ && sweep_phase_)
        tim_.ooc_load += steady_now() - t;
    return c;
}

BlockC ChainStore::load_cs(int b) {
    const double t = prof_ ? steady_now() : 0;
    BlockC c = take_iso(true, b);
    if (prof_ && sweep_phase_)
        tim_.ooc_load += steady_now() - t;
    return c;
}

BlockC ChainStore::isometry(bool sys, int k) {
    if (use_ooc_)
        return sys ? load_cs(k) : load_ce(k);
    return (sys ? CsysBc : CenvBc)[static_cast<std::size_t>(k)];
}

void ChainStore::save_guess(const char* tag, int b, const StateBlock& v) {
    if (v.part && v.held) {
        save_part(tag, b, StateBlock(v));
        return;
    }
    wait_part_save();
    for (int i = 0; i < kMaxRoots; ++i) // the other form of the entry, on every rank
        if (pager->has(root_name(part_name(tag), i), b))
            pager->remove(root_name(part_name(tag), i), b);
    if (!ctx_.comm.root())
        return;
    // Root 0 always has an entry (empty without a state); an absent other root has none and loads
    // empty, so an entry left by an earlier run is removed.
    if (v.nroots() == 0)
        pager->save_dotvec(tag, b, DotBlockVec());
    for (int i = 0; i < v.nroots(); ++i) {
        const std::string name = i == 0 ? std::string(tag) : tag + ("r" + std::to_string(i));
        if (i == 0 || !v.root(i).empty())
            pager->save_dotvec(name, b, v.root(i));
        else if (pager->has(name, b))
            pager->remove(name, b);
    }
}

void ChainStore::drop_guesses_from(int root) {
    if (!use_ooc_ || !pager)
        return;
    wait_part_save();
    for (const char* tag : {"Gf", "Gb"})
        for (int i = std::max(root, 1); i < kMaxRoots; ++i)
            for (const std::string& name : {root_name(tag, i), root_name(part_name(tag), i)}) {
                if (name[0] == 'G' && !ctx_.comm.root())
                    continue; // rank 0 keeps the whole entries
                for (int b = 0; b < K_; ++b)
                    if (pager->has(name, b))
                        pager->remove(name, b);
            }
}

bool ChainStore::load_guess(const char* tag, int b, StateBlock& out) {
    wait_part_save();
    bg_vote();
    int part = pager->has(part_name(tag), b) ? 1 : 0;
    if (ctx_.comm.size > 1)
        compop_allreduce_min(part);
    if (part && ctx_.comm.size > 1) { // every rank reads its own part
        StateBlock s;
        s.roots.resize(weights_.size());
        s.weights = weights_;
        for (int i = 0; i < s.nroots(); ++i)
            if (pager->has(root_name(part_name(tag), i), b))
                s.root(i) = pager->load_dotvec(root_name(part_name(tag), i), b);
        s.part = true;
        s.held = true;
        out = std::move(s);
        return true;
    }
    DotBlockVec first;
    if (!load_entry(tag, b, first))
        return false; // out stays as it was
    StateBlock s;
    s.roots.resize(weights_.size());
    s.weights = weights_;
    s.root(0) = std::move(first);
    for (int i = 1; i < s.nroots(); ++i)
        load_entry(tag + ("r" + std::to_string(i)), b, s.root(i));
    out = std::move(s);
    return true;
}

bool ChainStore::load_entry(const std::string& tag, int b, DotBlockVec& out) {
    const bool root0 = ctx_.comm.root();
    int have = root0 && pager->has(tag, b) ? 1 : 0;
    if (ctx_.comm.size > 1)
        compop_bcast_bytes(&have, sizeof have);
    if (!have)
        return false;
    if (ctx_.comm.size == 1) {
        out = pager->load_dotvec(tag, b);
        return true;
    }
    std::string bytes;
    if (root0) {
        std::ostringstream os;
        write_dotblockvec(os, pager->load_dotvec(tag, b), ctx_.sym.kind);
        bytes = os.str();
    }
    long long nb = static_cast<long long>(bytes.size());
    compop_bcast_bytes(&nb, sizeof nb);
    bytes.resize(static_cast<std::size_t>(nb));
    compop_bcast_bytes(bytes.data(), bytes.size());
    std::istringstream is(bytes);
    out = read_dotblockvec(is, ctx_.sym.kind);
    return true;
}

void ChainStore::load_warm(bool fwd, int b) {
    if (!use_ooc_)
        return;
    const double t = prof_ ? steady_now() : 0;
    load_guess(fwd ? "Gf" : "Gb", b, warm(fwd)[b]);
    if (prof_)
        tim_.ooc_load += steady_now() - t;
}

void ChainStore::save_free_warm(bool fwd, int b) {
    std::vector<StateBlock>& g = warm(fwd);
    const bool keep = weights_.size() == 1 || b == (fwd ? 0 : K_ - 2);
    if (!use_ooc_) {
        if (!keep)
            g[b] = StateBlock();
        return;
    }
    const double t = prof_ ? steady_now() : 0;
    if (keep && g[b].part && g[b].held)
        save_part(fwd ? "Gf" : "Gb", b, std::move(g[b])); // every rank its own part, in the background
    else if (keep)
        save_guess(fwd ? "Gf" : "Gb", b, g[b]);
    if (prof_)
        tim_.ooc_save += steady_now() - t;
    g[b] = StateBlock();
}

void ChainStore::hydrate_ab(RenormBlock& X, char side, int idx, bool stash_covered, const AbPrefix* pre) {
    if (!X.ab_stub || stash_covered)
        return;
    const double t0 = prof_ ? steady_now() : 0;
    abw->wait(side, idx);       // the spill write must land first
    ooc->wait_saved(side, idx); // the async block save reads X by reference —
                                // no mutation under its feet (sync mode: no-op)
    pager->load_ab(side, idx, X, pre);
    if (prof_)
        tim_.ooc_load += steady_now() - t0;
}

std::size_t ChainStore::ab_owned_doubles(const RenormBlock& X) const {
    const Distribution& dist = ctx_.dist;
    std::size_t d = 0;
    for (const auto* st : {&X.A, &X.B})
        for (const auto& kv : st->m) {
            if (dist.distributed() && dist.owner(kv.second.id.get()) != dist.rank())
                continue;
            d += kv.second.velems();
        }
    return d;
}

void ChainStore::hydrate_ab_bond(RenormBlock* L, int li, bool covL, RenormBlock* R, int ri, bool covR) {
    CProfScope _ab("ooc/ab-load");
    RenormBlock* w[2] = {(L && L->ab_stub && !covL) ? L : nullptr, (R && R->ab_stub && !covR) ? R : nullptr};
    const char ws[2] = {'L', 'R'};
    const int wi[2] = {li, ri};
    std::unique_ptr<AbPrefix> pre;
    if (abp) {
        CProfScope _w("ooc/ab-load-wait");
        for (int s = 0; s < 2 && !pre; ++s)
            if (w[s])
                pre = abp->take(ws[s], wi[s]);
        abp->cancel(); // a read of another block is no use here
    }
    const auto pre_of = [&](int s) -> const AbPrefix* {
        return pre && pre->side == ws[s] && pre->idx == wi[s] ? pre.get() : nullptr;
    };
    ab_ctx_.release_buffer();
    ab_win_r_ = -100;
    if (!w[0] && !w[1])
        return;
    bool dev = ab_device_;
    std::size_t total = 0;
    if (dev) {
        for (int s = 0; s < 2; ++s)
            if (w[s])
                total += ab_owned_doubles(*w[s]);
        // The bond's plan decides (the window next to the retained d_op slot and a U/V floor on
        // every rank); without one the same rule on this rank's baseline. The host path is correct
        // either way.
        if (const BondBudget* plan = ctx_.mem.bond_plan()) {
            dev = total > 0 && plan->ab_window_device;
        }
        else {
            const std::size_t freeB = mem_device_baseline();
            const std::size_t need = (total + gpu_bs_dop_slot_doubles() + (std::size_t{128} << 20)) * sizeof(double);
            if (total == 0 || freeB == 0 || need > freeB)
                dev = false;
        }
    }
    if (!dev) {
        for (int s = 0; s < 2; ++s)
            if (w[s])
                hydrate_ab(*w[s], ws[s], wi[s], false, pre_of(s));
        return;
    }
    const double t0 = prof_ ? steady_now() : 0;
    ab_ctx_.alloc_resident(total);
    std::size_t cur = 0;
    for (int s = 0; s < 2; ++s)
        if (w[s]) {
            abw->wait(ws[s], wi[s]);       // the spill write must land first
            ooc->wait_saved(ws[s], wi[s]); // no mutation under the async block save
            cur = pager->load_ab_device(ws[s], wi[s], *w[s], ab_ctx_, ab_ctx_.stash_buffer(), cur, pre_of(s));
        }
    if (cur != total)
        throw std::runtime_error("hydrate_ab_bond: the A/B spill stream does not match the owned share");
    if (w[1])
        ab_win_r_ = ri;
    if (prof_)
        tim_.ooc_load += steady_now() - t0;
}

void ChainStore::prefetch_ab(char side, int idx) {
    if (!abp)
        return;
    const long c = ctx_.cfg.ab_prefetch_bytes;
    abp->start(side, idx, c > 0 ? static_cast<std::size_t>(c) : mem_host_room_free() / 2);
}

double ChainStore::save_wait_s() const {
    return use_ooc_ ? ooc->save_wait_s() : tim_.ooc_save;
}

double ChainStore::load_wait_s() const {
    return use_ooc_ ? ooc->load_wait_s() : tim_.ooc_load;
}

double ChainStore::scratch_mb() const {
    if (!use_ooc_ || !pager)
        return 0.0;
    std::error_code ec;
    double mb = 0.0;
    for (std::filesystem::recursive_directory_iterator it(pager->dir(), ec), end; !ec && it != end; ++it)
        if (it->is_regular_file(ec))
            mb += static_cast<double>(it->file_size(ec)) / 1048576.0;
    return mb;
}

void ChainStore::scratch_kind_bytes(std::size_t (&bytes)[kScratchKinds]) const {
    // The renormalized blocks (blk_*), their spilled A/B (ab_*), the isometries (Cs/Ce) and the warm
    // starts (Gf/Gb, Gfr<i>/Gbr<i> for root i, and the parts Pf/Pb, Pfr<i>/Pbr<i>).
    for (std::size_t& b : bytes)
        b = 0;
    if (!use_ooc_ || !pager)
        return;
    std::error_code ec;
    for (std::filesystem::directory_iterator it(pager->dir(), ec), end; !ec && it != end; ++it) {
        if (!it->is_regular_file(ec))
            continue;
        const std::string f = it->path().filename().string();
        const int k =
            f.rfind("blk_", 0) == 0  ? 0
            : f.rfind("ab_", 0) == 0 ? 1
            : (f.rfind("Cs_", 0) == 0 || f.rfind("Ce_", 0) == 0 || f.rfind("Csp_", 0) == 0 || f.rfind("Cep_", 0) == 0)
                ? 2
            : (f.rfind("Gf_", 0) == 0 || f.rfind("Gb_", 0) == 0 || f.rfind("Gfr", 0) == 0 || f.rfind("Gbr", 0) == 0
               || f.rfind("Pf_", 0) == 0 || f.rfind("Pb_", 0) == 0 || f.rfind("Pfr", 0) == 0 || f.rfind("Pbr", 0) == 0)
                ? 3
                : 4;
        const std::uintmax_t n = it->file_size(ec);
        if (!ec)
            bytes[k] += static_cast<std::size_t>(n);
    }
}

void ChainStore::scratch_by_kind(bool root) const {
    // The scratch by kind summed over the ranks, and the largest rank's.
    if (!use_ooc_ || !pager)
        return;
    std::size_t by[kScratchKinds];
    scratch_kind_bytes(by);
    double kb[5];
    for (int k = 0; k < 5; ++k)
        kb[k] = static_cast<double>(by[k]) / 1e9;
    double ks[5], km[5];
    std::copy(kb, kb + 5, ks);
    std::copy(kb, kb + 5, km);
    compop_allreduce_sum(ks, 5);
    compop_allreduce_max_doubles(km, 5);
    if (root)
        std::fprintf(stderr,
                     "  OOC scratch by kind, GB (all ranks / largest rank): blocks %.0f/%.1f · A/B spill "
                     "%.0f/%.1f · truncation %.0f/%.1f · warm starts %.0f/%.1f · other %.0f/%.1f\n",
                     ks[0],
                     km[0],
                     ks[1],
                     km[1],
                     ks[2],
                     km[2],
                     ks[3],
                     km[3],
                     ks[4],
                     km[4]);
}

void ChainStore::release(RetainedState& keep, bool psi_fwd, int psi_bond) {
    if (iso_ahead_.valid())
        iso_ahead_.wait(); // the pager moves on below
    wait_part_save();
    wait_iso_save();
    // The retained chain is whole: an isometry kept by its owners is gathered (every rank, in site
    // order), in memory or on the pager.
    for (int k = 0; k < K_; ++k)
        for (const bool sys : {true, false}) {
            BlockC& c = (sys ? CsysBc : CenvBc)[static_cast<std::size_t>(k)];
            if (c.part())
                c = iso_view(c, nullptr, ctx_.comm);
            if (use_ooc_ && pager && pager->has(sys ? "Cs" : "Ce", k)) {
                BlockC f = pager->load_blockc(sys ? "Cs" : "Ce", k);
                if (f.part())
                    pager->save_blockc(sys ? "Cs" : "Ce", k, iso_view(f, nullptr, ctx_.comm));
            }
        }
    // Several roots keep warm starts at the half-start bonds only: the state at the retained bond is
    // then the hand-off copy the opposite half starts from. The entry of the half's own direction
    // at that bond is not written by such a run, and one left by an earlier one-root run is stale.
    const bool roots = weights_.size() > 1;
    const char* tag = (psi_fwd != roots) ? "Gf" : "Gb";
    const bool loaded = use_ooc_ && pager && load_guess(tag, psi_bond, keep.psi);
    std::vector<StateBlock>& gvec = warm(psi_fwd);
    if (!loaded && !gvec.empty())
        keep.psi = std::move(gvec[static_cast<std::size_t>(psi_bond)]);
    if (!loaded && roots && keep.psi.empty() && !warm(!psi_fwd).empty())
        keep.psi = warm(!psi_fwd)[static_cast<std::size_t>(psi_bond)];
    if (!use_ooc_) { // the warm starts for a later resume (out of core: on the pager)
        keep.guessF = std::move(guessF);
        keep.guessB = std::move(guessB);
    }
    keep.Lblk = std::move(Lblk);
    keep.Rblk = std::move(Rblk);
    keep.CsysBc = std::move(CsysBc);
    keep.CenvBc = std::move(CenvBc);
    if (abp)
        abp->cancel();
    keep.ooc = std::move(ooc);
    keep.pager = std::move(pager);
}

} // namespace compop
