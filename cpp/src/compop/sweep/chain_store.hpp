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

// The chain's storage through a run. Private to cpp/src/compop.
#pragma once

#include <future>
#include <memory>
#include <string>
#include <vector>

#include "compop/core/blockvec.hpp"
#include "compop/core/state_block.hpp"
#include "compop/decimate/renorm_bs.hpp"
#include "compop/memory/report.hpp" // kScratchKinds
#include "compop/store/async_ooc.hpp"
#include "compop/store/block_pager.hpp"
#include "compop/store/renorm_block.hpp"
#include "compop/store/residency.hpp"
#include "compop/sweep/driver.hpp"
#include "compop/sweep/retained.hpp"
#include "compop/sweep/sweep_prof.hpp"

namespace compop {

// The renormalized blocks of both sides, the isometries and the per-bond warm starts of a run
// and, out of core, the pager that holds
// them, its asynchronous front-end, and the A/B spill of the host offload with its device
// window. Only a sliding window of blocks is resident; a block is freed only after it is saved,
// and ensure_l/ensure_r reload on demand, so over-eviction costs a reload, never a wrong result.
// The isometries and the warm starts are saved and loaded synchronously.
//
// Member order matters: the async front-end reads the blocks by reference while it drains, the A/B
// writer writes through the pager and the A/B read ahead reads through both, so the blocks are
// declared first, then the pager, the front-end, the writer and the read ahead (destroyed in
// reverse: read ahead, writer, front-end, pager, blocks).
class ChainStore {
public:
    // A chain of K sites. Out of core, the pager is the retained state's when `adopt` holds one
    // (a resume: its scratch holds the retained blocks), else a fresh one; the A/B offload needs
    // the pager and the GPU grow. weights: the run's roots'.
    ChainStore(const RunContext& ctx,
               int K,
               const RunOptions& opts,
               RetainedState* adopt,
               std::vector<double> weights = {1.0});
    ~ChainStore();
    ChainStore(const ChainStore&) = delete;
    ChainStore& operator=(const ChainStore&) = delete;

    // Take over the retained chains: blocks and both isometry sides from a resume; a trial start
    // keeps only the isometries of its side (sys: the system chain) and drops the rest, so the
    // rebuild never holds two chains at once.
    void adopt_chains(RetainedState& keep, bool trial, bool sys);
    // Take over the retained in-memory warm starts (out of core they are on the pager already), with
    // the run's roots.
    void adopt_warm(RetainedState& keep);
    // The weights of the run's roots.
    const std::vector<double>& weights() const { return weights_; }

    // Whether the chain is paged out of core.
    bool ooc_on() const { return use_ooc_; }
    // Out of core from here on (scratch_dir empty: COMPOP_SCRATCH or the default): the blocks,
    // isometries and warm starts held so far go to the pager. Collective. The A/B offload stays as
    // the run started.
    void enable_ooc(const std::string& scratch_dir);
    // Whether the A/B host offload is on.
    bool ab_off() const { return ab_off_; }
    // The A/B window may be a device region.
    bool ab_device() const { return ab_device_; }
    // From here on the isometry I/O counts toward the sweep's OOC timers.
    void set_sweep_phase() { sweep_phase_ = true; }

    // The blocks: L[k] = {0..k}, R[k] = {k..K-1}. ensure_* reloads a paged-out block; save_* writes
    // one back in the background; free_* waits for that write and drops the resident copy (the device
    // registries resolve its operators by id, so its buffers need no scrub); drop removes the files of
    // a block the run will not read again (the one-orbital edge blocks stay).
    RenormBlock& ensure_l(int i);
    RenormBlock& ensure_r(int i);
    void save_l(int i);
    void save_r(int i);
    void free_l(int i);
    void free_r(int i);
    void drop(char side, int i);
    // The shape of L[i] / R[i] when it was last saved (empty before): it outlives a paged-out copy.
    const BlockShape& shape(char side, int i) const;

    // The isometries: save_free_* persists the one that produced L[b] / R[b] and frees it in memory;
    // load_* reads a fresh copy (an empty one when it was never built, e.g. the untruncated edge).
    void save_free_cs(int b);
    void save_free_ce(int b);
    BlockC load_cs(int b);
    BlockC load_ce(int b);
    // Read one isometry ahead in the background (the far one of a bond's prediction, known at the
    // bond's start); load_cs / load_ce take it when it is the one asked for. One read at a time.
    void prefetch_iso(bool sys, int b);
    // With Config::iso_async the saves above write in the background, one at a time: this waits for
    // the last one on every rank, then a barrier, so that every rank reads complete files after it
    // (the shared copy is rank 0's). A half reads the isometries of its own side only after it
    // (the checkpoint); the other side's were written in the half before. Collective out of core.
    void iso_saves_done();
    // The isometry of site k on one side (sys: the system chain): a fresh copy from the pager out
    // of core, else from memory.
    BlockC isometry(bool sys, int k);

    // A whole warm start is the same on every rank, so only rank 0 keeps it on disk, root i ≥ 1 under
    // the entry <tag>r<i>. A distributed one (StateBlock::part) is kept by every rank, its own part
    // under the entry P<direction> (Pf, Pb, Pfr<i>, ...) in its own directory. load_guess is
    // collective: when every rank has the part entry each reads its own back, else rank 0 reads the
    // whole entry and hands its bytes to the others; the loaded state carries the run's roots, those
    // the file lacks empty. Saving one form of an entry removes the other.
    void save_guess(const char* tag, int b, const StateBlock& v);
    bool load_guess(const char* tag, int b, StateBlock& out);
    // Remove the warm-start entries of roots `root` and above at every bond (out of core): the roots
    // of an earlier run of more roots. Collective.
    void drop_guesses_from(int root);
    // The per-direction warm start of bond b: out of core it is loaded at the top of its bond, saved
    // and freed at the bottom (it is only reused by the same bond in the next half of the same
    // direction). With several roots only the warm start of a half's first bond is kept, the one a
    // half reads, in memory too.
    std::vector<StateBlock>& warm(bool fwd) { return fwd ? guessF : guessB; }
    void load_warm(bool fwd, int b);
    void save_free_warm(bool fwd, int b);

    // A/B host offload: hydrate a block's stubs from the pager spill (a no-op for full blocks, or
    // when the device stash covers the block). `pre`: the spill's first bytes, read ahead.
    void hydrate_ab(RenormBlock& X, char side, int idx, bool stash_covered, const AbPrefix* pre = nullptr);
    // One bond's A/B window, both sides at once: device mode streams the spill files straight into
    // the window (the host stays stubs); otherwise, or when the window would crowd the matvec pool,
    // the stubs are hydrated in place. The previous bond's window is released either way. A spill
    // read ahead for one of the two blocks is taken from memory; any other read ahead is dropped.
    void hydrate_ab_bond(RenormBlock* L, int li, bool covL, RenormBlock* R, int ri, bool covR);
    // Read the A/B spill of (side, idx) into host memory in the background, for the hydration of a
    // later bond: at most one block's spill, and at most half the host room the rank has left (or
    // ab_prefetch_bytes). Replaces the read before it.
    void prefetch_ab(char side, int idx);
    int ab_window_r() const { return ab_win_r_; } // the R block whose A/B share is in the window, else -100
    // The device context of the A/B window.
    GpuBondCtx& ab_ctx() { return ab_ctx_; }

    // The residual OOC waits the async front-end could not hide (the sync timers without it).
    double save_wait_s() const;
    double load_wait_s() const;
    // This rank's scratch directory size in MB (0 without OOC), and the scratch by kind of file over
    // the ranks (collective; rank 0 prints).
    double scratch_mb() const;
    void scratch_by_kind(bool root) const;
    // This rank's scratch bytes by kind (blocks, A/B spill, isometries, warm starts, other); zeros
    // without OOC.
    void scratch_kind_bytes(std::size_t (&bytes)[kScratchKinds]) const;

    // Hand the chain to a retained state: blocks, isometries, the pager and its front-end, the warm
    // starts (out of core: on the pager) and the final two-site state of the last half, at bond
    // psi_bond after a forward (psi_fwd) or backward half. Collective out of core.
    void release(RetainedState& keep, bool psi_fwd, int psi_bond);

    // The blocks, the isometries and the warm starts by site or bond, and out of core the pager,
    // its asynchronous front-end and the A/B writer and read ahead of the offload.
    std::vector<RenormBlock> Lblk, Rblk;
    std::vector<BlockC> CsysBc, CenvBc;
    std::vector<StateBlock> guessF, guessB;
    std::unique_ptr<BlockPager> pager;
    std::unique_ptr<AsyncOoc> ooc;
    std::unique_ptr<AbWriter> abw;
    std::unique_ptr<AbPrefetch> abp;

private:
    // This rank's owned A/B share of block X (virtual doubles): what the spill of X holds, which
    // sizes the device window the spill is read into.
    std::size_t ab_owned_doubles(const RenormBlock& X) const;

    // One entry of a warm start: rank 0 reads it and hands it to the others. Collective.
    bool load_entry(const std::string& tag, int b, DotBlockVec& out);
    // A distributed warm start: this rank's part written in the background (one write at a time),
    // the whole entry removed; the wait for the write.
    void save_part(const char* tag, int b, StateBlock&& v);
    void wait_part_save();
    std::future<void> part_save_;
    // The first error of a background write on this rank (empty: none). The waits never throw; the
    // next vote (iso_saves_done, load_guess) stops every rank together with it.
    std::string bg_error_;
    void take_bg(std::future<void>& f);
    // Every rank stops when a background write failed on any rank. Collective.
    void bg_vote();

    const RunContext& ctx_;
    int K_;
    std::vector<double> weights_;
    bool use_ooc_, ab_off_, ab_device_, prof_;
    SweepTimers& tim_;
    bool sweep_phase_ = false;
    std::vector<BlockShape> shape_l_, shape_r_;
    GpuBondCtx ab_ctx_;
    int ab_win_r_ = -100;
    // The background write of an isometry (Config::iso_async), its tag and bond, and the wait for it.
    std::future<void> iso_save_;
    std::string iso_save_tag_;
    int iso_save_b_ = -1;
    void wait_iso_save();
    void save_iso(const char* tag, int b, BlockC& c);
    // The isometry read ahead (prefetch_iso), after the pager it reads through.
    std::future<BlockC> iso_ahead_;
    bool iso_ahead_sys_ = false;
    int iso_ahead_b_ = -1;
    // The isometry from the read ahead when it is (sys, b), else a read now.
    BlockC take_iso(bool sys, int b);
};

} // namespace compop
