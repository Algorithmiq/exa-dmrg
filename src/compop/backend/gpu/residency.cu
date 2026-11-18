#include "compop/backend/device.hpp"
#include "compop/store/residency.hpp"

#include "compop/backend/gpu/internal.cuh"
#include "compop/backend/gpu/util.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/util/rssmark.hpp"

#include "compop/backend/gpu/port.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace compop {

using namespace detail;

namespace {
// COMPOP_RESID_CHECK: every lookup resolves by pointer and by id and the two are compared. 1 aborts
// on a mismatch, 2 only counts it. The counts are reported at exit, one line per rank.
struct ResidCheck {
    int mode = 0;
    int rank = -1;
    std::atomic<long> lookups{0}, agree{0}, anon{0}, anon_named{0}, mismatch{0}, id_only_live{0}, slices{0},
        slice_id{0}, slice_doubles{0}, add_diff{0}, flat{0}, stacks{0}, stacks_reordered{0};
    // per purge site: lookups only a ghost answers (and of those, ghosts of a slot that was never
    // filled), ghosts ahead of a later hit; ids a purge moved to the ghosts (and of those, pending
    // uploads), anonymous keys it removed
    std::atomic<long> ghost[kPurgeSites], ghost_pending[kPurgeSites], shadow[kPurgeSites], purged[kPurgeSites],
        purged_pending[kPurgeSites], purged_anon[kPurgeSites];
    std::atomic<int> notes{0};
    ResidCheck() {
        const char* v = std::getenv("COMPOP_RESID_CHECK");
        mode = v && *v ? std::atoi(v) : 0;
        for (int s = 0; s < kPurgeSites; ++s)
            ghost[s] = ghost_pending[s] = shadow[s] = purged[s] = purged_pending[s] = purged_anon[s] = 0;
    }
    ~ResidCheck() {
        if (mode)
            report();
    }
    bool note() { return notes.fetch_add(1) < 8; }
    void report() const {
        std::string g;
        for (int s = 0; s < kPurgeSites; ++s) {
            char buf[128];
            std::snprintf(buf,
                          sizeof buf,
                          " %s=%ld/%ld/%ld/%ld/%ld/%ld",
                          purge_site_name(static_cast<PurgeSite>(s)),
                          purged[s].load(),
                          purged_pending[s].load(),
                          purged_anon[s].load(),
                          ghost[s].load(),
                          ghost_pending[s].load(),
                          shadow[s].load());
            g += buf;
        }
        std::fprintf(
            stderr,
            "[resid-check] rank %d lookups %ld agree %ld anon %ld anon-named %ld mismatch %ld id-only-live %ld "
            "slices %ld slice-id %ld (%ld doubles) add-diff %ld flat %ld comps-stacks %ld/%ld-reordered "
            "site(purged/purged-pending/purged-anon/ghost/ghost-pending/shadow):%s\n",
            rank,
            lookups.load(),
            agree.load(),
            anon.load(),
            anon_named.load(),
            mismatch.load(),
            id_only_live.load(),
            slices.load(),
            slice_id.load(),
            slice_doubles.load(),
            add_diff.load(),
            flat.load(),
            stacks.load(),
            stacks_reordered.load(),
            g.c_str());
    }
};
ResidCheck& rcheck() {
    static ResidCheck c;
    return c;
}
} // namespace

bool compop_resid_check_on() {
    return rcheck().mode != 0;
}

void compop_resid_check_order(bool reordered) {
    ResidCheck& rc = rcheck();
    if (!rc.mode)
        return;
    ++rc.stacks;
    if (reordered)
        ++rc.stacks_reordered;
}

void compop_resid_check_flat(const OperandHandle& h, long ptr_slot, long id_slot, bool ptr_named) {
    ResidCheck& rc = rcheck();
    if (!rc.mode)
        return;
    if (rc.rank < 0)
        rc.rank = compop_mpi().rank;
    ++rc.lookups;
    ++rc.flat;
    if (!h.id.named() || h.off != 0) {
        ++(h.id.named() ? rc.slices : rc.anon);
        if (!h.id.named() && ptr_slot >= 0 && ptr_named)
            ++rc.anon_named;
        return;
    }
    if (ptr_slot == id_slot) {
        ++rc.agree;
        return;
    }
    if (ptr_slot < 0) {
        ++rc.id_only_live;
        if (rc.note())
            std::fprintf(stderr,
                         "[resid-check] rank %d id-only-live %s in the streamed layout\n",
                         rc.rank,
                         to_string(h.id).c_str());
        return;
    }
    ++rc.mismatch;
    std::fprintf(stderr,
                 "[resid-check] rank %d MISMATCH %s in the streamed layout: pointer slot %ld, id slot %ld\n",
                 rc.rank,
                 to_string(h.id).c_str(),
                 ptr_slot,
                 id_slot);
    if (rc.mode == 1)
        std::abort();
}

// Per-bond resident operator context: the bond's stored qop blocks uploaded ONCE, shared
// by the matvec + grow. add() accumulates distinct blocks (deduped by host ptr) with their offsets; the
// bulk H2D is lazy (on first device() after the last add) into a grow-only pooled buffer. reset() starts
// a new bond (buffer kept). device() returns the resident device ptr of a cached block, else nullptr.
struct GpuBondCtx::Impl {
    double* d = nullptr;
    MemTag tag = MemTag::BondCtx; // what the ledger books the device buffer under
    std::size_t cap = 0, total = 0;
    std::unordered_map<const double*, std::size_t> off; // block host-ptr → offset in d (O(1) device())
    // Slots whose device copy holds the TRANSPOSE of the host block the key names. The hydrated
    // cre/des region uses them: des = creᵀ exactly (the grow's own invariant), so registering the
    // des key on the cre slot removes half the region — the per-bond ~4·K·M² one that does not
    // shrink with the rank count. Every consumer resolves stored operators through ONE point per
    // executor, and both already carry a per-operand transpose flag, so the flag is XORed there
    // (and the operand's leading dimension is the other of its two dims).
    std::unordered_set<const double*> tr_keys;
    // The ids of the registered blocks: the slot of every named block, the id each registered
    // host buffer names, how many buffers name an id, and the ids a purge took away from their
    // last buffer (with the site and whether the slot was still waiting for its upload).
    struct IdSlot {
        std::size_t off;
        bool tr;
    };
    struct Ghost {
        PurgeSite site;
        bool pending;
    };
    std::unordered_map<OperandId, IdSlot, OperandIdHash> id_off;
    std::unordered_map<const double*, OperandId> ptr_id;
    std::unordered_map<OperandId, int, OperandIdHash> id_refs;
    std::unordered_map<OperandId, Ghost, OperandIdHash> ghost;
    std::vector<const double*> hp;
    std::vector<int> hs;
    bool uploaded = false;
    bool parked = false; // the device buffer sits in `hpark` (park())
    std::vector<double> hpark;
    std::size_t up_total = 0; // doubles already on the device (prefix of the layout) — incremental finalize
    // Cross-bond chaining: a fallback ctx = the PREDECESSOR block's resident stash. add() skips
    // blocks already resident there (they are NOT re-uploaded), and device() falls back to it — so
    // grow(b+1)'s projection REFERENCES grow(b)'s device-resident A,B instead of re-staging and
    // re-uploading them (renormalized operators stay on the GPU across bonds).
    Impl* parent = nullptr;
    // Process-wide LAST-RESORT context (the per-bond distributed cre/des device region): every
    // chain ends here, so the region needs no per-call-site wiring. Guarded against self-lookup.
    static Impl* cd;
    static Impl* ab; // frozen-side A/B region (see set_ab) -- second chain-tail fallback
    // Live-Impl registry for stale-key purging: every ctx registry is keyed by HOST pointers, and
    // a host block that dies while a registry entry survives leaves a key a recycled heap address
    // can false-hit later (OOC frees blocks mid-run, so malloc reuse is routine there). Producers
    // of dying block data call compop_gpu_purge_host_keys, which scrubs EVERY live registry.
    static std::mutex reg_mtx;
    static std::unordered_set<Impl*> live;
    Impl() {
        std::lock_guard<std::mutex> lk(reg_mtx);
        live.insert(this);
    }
    ~Impl() {
        {
            std::lock_guard<std::mutex> lk(reg_mtx);
            live.erase(this);
        }
        gpu_free(d);
    }
    void clear_ids() {
        id_off.clear();
        ptr_id.clear();
        id_refs.clear();
        ghost.clear();
    }
    // The buffer h no longer names its id; the id leaves the mirror with its last buffer.
    void unname(const double* h) {
        const auto it = ptr_id.find(h);
        if (it == ptr_id.end())
            return;
        const OperandId id = it->second;
        ptr_id.erase(it);
        if (--id_refs[id] == 0) {
            id_refs.erase(id);
            id_off.erase(id);
        }
    }
    // Mirror a registration of h at slot o: the id (when named) resolves to the same slot.
    void name(const double* h, const OperandId& id, std::size_t o, bool tr) {
        unname(h);
        if (!id.named())
            return;
        ptr_id.emplace(h, id);
        ++id_refs[id];
        id_off[id] = IdSlot{o, tr};
        ghost.erase(id);
    }
    void reset() {
        off.clear();
        tr_keys.clear();
        clear_ids();
        hp.clear();
        hs.clear();
        total = 0;
        uploaded = false;
        parked = false; // a parked copy is dropped with the registry it belonged to
        std::vector<double>().swap(hpark);
        up_total = 0;
    }
    // Scrub dying host keys: drop their resolution entries AND their pending uploads (finalize
    // indexes off[hp[k]], so a purged key must leave hp/hs too; the assigned offsets of the
    // remaining blocks are untouched — a purged slot just goes unused).
    void purge(const std::unordered_set<const double*>& ks, PurgeSite site) {
        bool any = false;
        for (const double* k : ks) {
            const auto pi = ptr_id.find(k);
            if (pi != ptr_id.end()) {
                const OperandId id = pi->second;
                const auto o = off.find(k);
                const bool pending = o != off.end() && !uploaded_slot(o->second);
                unname(k);
                if (!id_off.count(id)) {
                    ghost[id] = Ghost{site, pending};
                    if (rcheck().mode) {
                        ++rcheck().purged[static_cast<int>(site)];
                        if (pending)
                            ++rcheck().purged_pending[static_cast<int>(site)];
                    }
                }
            }
            else if (rcheck().mode && off.count(k)) {
                ++rcheck().purged_anon[static_cast<int>(site)];
            }
            any = off.erase(k) != 0 || any;
            tr_keys.erase(k);
        }
        if (!any || hp.empty())
            return;
        std::size_t w = 0;
        for (std::size_t r = 0; r < hp.size(); ++r)
            if (ks.count(hp[r]) == 0) {
                hp[w] = hp[r];
                hs[w] = hs[r];
                ++w;
            }
        hp.resize(w);
        hs.resize(w);
    }
    // ---- resolution: this context, its parent chain, then the process-wide regions ----------
    struct Hit {
        const Impl* at = nullptr;
        std::size_t off = 0;
        bool tr = false;
        int pos = -1; // place in the walk
        explicit operator bool() const { return at != nullptr; }
    };
    // Walk the chain, then (at its tail) the cre/des and the A/B regions; own(c, region, hit) tests
    // one context.
    template <class Own>
    Hit walk(Own&& own) const {
        int pos = 0;
        const Impl* c = this;
        for (;; ++pos) {
            Hit h;
            if (own(c, false, h)) {
                h.at = c;
                h.pos = pos;
                return h;
            }
            if (!c->parent)
                break;
            c = c->parent;
        }
        for (const Impl* rg : {cd, ab}) {
            ++pos;
            if (!rg || rg == c)
                continue;
            Hit h;
            if (own(rg, true, h)) {
                h.at = rg;
                h.pos = pos;
                return h;
            }
        }
        return Hit{};
    }
    // skip_named: only a buffer registered without an id answers (an anonymous handle never
    // resolves to a named block).
    static bool own_ptr(const Impl* c, const double* p, Hit& h, bool skip_named = false) {
        const auto it = c->off.find(p);
        if (it == c->off.end() || (skip_named && c->ptr_id.count(p) != 0))
            return false;
        h.off = it->second;
        h.tr = c->tr_keys.count(p) != 0;
        return true;
    }
    // The slot of id, or of the row slice starting `off` elements into the block (a slot that holds
    // the block transposed holds no row slice).
    static bool own_id(const Impl* c, const OperandId& id, Hit& h, long off = 0) {
        const auto it = c->id_off.find(id);
        if (it == c->id_off.end() || (off != 0 && it->second.tr))
            return false;
        h.off = it->second.off + static_cast<std::size_t>(off);
        h.tr = it->second.tr;
        return true;
    }
    // The key a handle resolves by: its id, or the host buffer of an anonymous handle.
    static bool by_id(const OperandHandle& h) { return resolves_by_id(h); }
    static bool own_key(const Impl* c, const OperandHandle& h, bool idkey, Hit& x) {
        return idkey ? own_id(c, h.id, x, h.off) : own_ptr(c, h.host, x, !h.id.named());
    }
    // The handle's slot along the walk. bind: the contexts are read (a parked one throws, pending
    // uploads go up first).
    Hit resolve(const OperandHandle& h, bool bind) const {
        const bool idkey = by_id(h);
        auto key = [&](const Impl* c, bool region, Hit& x) {
            if (bind && !region) {
                if (c->parked)
                    throw std::runtime_error("GpuBondCtx: a parked context was read before unpark()");
                const_cast<Impl*>(c)->finalize();
            }
            return own_key(c, h, idkey, x);
        };
        const Hit a = walk(key);
        if (rcheck().mode) {
            const Hit p = walk([&](const Impl* c, bool, Hit& x) { return own_ptr(c, h.host, x); });
            const Hit i = !h.id.named() ? Hit{}
                          : idkey       ? a
                                        : walk([&](const Impl* c, bool, Hit& x) { return own_id(c, h.id, x, h.off); });
            check(h, p, i);
        }
        return a;
    }
    // The first ghost of id along the walk.
    Hit ghost_of(const OperandId& id, Ghost* g) const {
        return walk([&](const Impl* c, bool, Hit&) {
            const auto it = c->ghost.find(id);
            if (it == c->ghost.end())
                return false;
            *g = it->second;
            return true;
        });
    }
    // A decision that found h nowhere but a ghost would answer it: in this context only (own) or
    // along the walk past it.
    void ghost_note(const OperandHandle& h, bool elsewhere) const {
        Ghost g{};
        bool hit = false;
        if (elsewhere)
            hit = static_cast<bool>(walk([&](const Impl* c, bool, Hit&) {
                if (c == this)
                    return false;
                const auto it = c->ghost.find(h.id);
                if (it == c->ghost.end())
                    return false;
                g = it->second;
                return true;
            }));
        else if (const auto it = ghost.find(h.id); it != ghost.end()) {
            g = it->second;
            hit = true;
        }
        if (!hit)
            return;
        ++rcheck().ghost[static_cast<int>(g.site)];
        if (g.pending)
            ++rcheck().ghost_pending[static_cast<int>(g.site)];
    }
    // Compare the pointer and the id resolution of one lookup.
    void check(const OperandHandle& h, const Hit& p, const Hit& i) const {
        ResidCheck& rc = rcheck();
        if (rc.rank < 0)
            rc.rank = compop_mpi().rank;
        ++rc.lookups;
        if (!h.id.named()) {
            ++rc.anon;
            if (p && p.at->ptr_id.count(h.host))
                ++rc.anon_named;
            return;
        }
        if (h.off != 0) { // a row slice: its pointer is inside the block
            ++rc.slices;
            if (i && !p) {
                ++rc.slice_id;
                rc.slice_doubles += h.size;
            }
            return;
        }
        Ghost g{};
        const Hit gh = ghost_of(h.id, &g);
        if (gh && (!p || gh.pos < p.pos))
            ++(p ? rc.shadow : rc.ghost)[static_cast<int>(g.site)];
        if (gh && !p && g.pending)
            ++rc.ghost_pending[static_cast<int>(g.site)];
        if (p && i && p.at == i.at && p.off == i.off && p.tr == i.tr) {
            ++rc.agree;
            return;
        }
        if (!p && !i) {
            if (!gh)
                ++rc.agree;
            return;
        }
        if (!p) {
            ++rc.id_only_live;
            if (rc.note())
                std::fprintf(stderr,
                             "[resid-check] rank %d id-only-live %s at walk %d off %zu\n",
                             rc.rank,
                             to_string(h.id).c_str(),
                             i.pos,
                             i.off);
            return;
        }
        ++rc.mismatch;
        std::fprintf(stderr,
                     "[resid-check] rank %d MISMATCH %s: pointer at walk %d off %zu tr %d, id %s\n",
                     rc.rank,
                     to_string(h.id).c_str(),
                     p.pos,
                     p.off,
                     p.tr ? 1 : 0,
                     i ? ("at walk " + std::to_string(i.pos) + " off " + std::to_string(i.off)).c_str() : "missing");
        if (rc.mode == 1)
            std::abort();
    }
    bool has(const OperandHandle& h) const { return static_cast<bool>(resolve(h, false)); }
    // Resident in the parent chain or, with no parent, in a process-wide region.
    bool resident_elsewhere(const OperandHandle& h) const {
        const bool idkey = by_id(h);
        const bool a =
            static_cast<bool>(walk([&](const Impl* c, bool, Hit& x) { return c != this && own_key(c, h, idkey, x); }));
        if (rcheck().mode && h.id.named()) {
            const bool other = static_cast<bool>(walk([&](const Impl* c, bool, Hit& x) {
                return c != this && (idkey ? own_ptr(c, h.host, x) : own_id(c, h.id, x));
            }));
            if (!a && !other)
                ghost_note(h, true);
            if (other != a) {
                ++rcheck().add_diff;
                if (rcheck().note())
                    std::fprintf(stderr,
                                 "[resid-check] rank %d add: %s resident elsewhere by pointer %d, by id %d\n",
                                 rcheck().rank,
                                 to_string(h.id).c_str(),
                                 idkey ? other : a,
                                 idkey ? a : other);
            }
        }
        return a;
    }
    // Registered in this context itself.
    bool has_own(const OperandHandle& h) const {
        Hit x;
        const bool idkey = by_id(h);
        const bool a = own_key(this, h, idkey, x);
        if (rcheck().mode && h.id.named() && h.off == 0) {
            const bool other = idkey ? own_ptr(this, h.host, x) : own_id(this, h.id, x);
            if (!a && !other)
                ghost_note(h, false);
            if (other != a) {
                ++rcheck().add_diff;
                if (rcheck().note())
                    std::fprintf(stderr,
                                 "[resid-check] rank %d own: %s registered by pointer %d, by id %d\n",
                                 rcheck().rank,
                                 to_string(h.id).c_str(),
                                 idkey ? other : a,
                                 idkey ? a : other);
            }
        }
        return a;
    }
    // Whether the slot at offset o holds its block on the device (filled in place, or uploaded).
    bool uploaded_slot(std::size_t o) const { return o < up_total; }
    void add(const std::vector<OperandHandle>& blocks) {
        for (const OperandHandle& b : blocks) {
            if (has_own(b))
                continue;
            if (resident_elsewhere(b))
                continue;        // resident in the predecessor or a region → reference, no upload
            off[b.host] = total; // replaces the key of a block that died at this address
            tr_keys.erase(b.host);
            name(b.host, b.id, total, false);
            total += static_cast<std::size_t>(b.size);
            hp.push_back(b.host);
            hs.push_back(static_cast<int>(b.size));
        }
        uploaded = false;
    }
    void finalize() {
        if (uploaded)
            return;
        // INCREMENTAL: add() after a finalize (A/B uploaded for the forming, then the fresh P/Q
        // registered on top) only uploads the NEW tail; the already-uploaded prefix moves by D2D
        // on a realloc instead of being re-copied from the host.
        if (total > cap) {
            double* nd = nullptr;
            check_gpu(gpu_malloc(&nd, (total ? total : 1) * sizeof(double), tag), "ctx cudaMalloc");
            if (up_total)
                check_gpu(cudaMemcpy(nd, d, up_total * sizeof(double), cudaMemcpyDeviceToDevice), "ctx D2D grow");
            gpu_free(d);
            d = nd;
            cap = total;
        }
        // Bounded staging window (mirrors the matvec op upload): copy blocks into a 32 MB span and
        // flush each span with one bulk H2D. Per-block cudaMemcpy from pageable memory is far slower
        // (thousands of tiny synchronous H2D launches), and ONE full-size concat needs an O(sources)
        // host transient — the window keeps the bulk-copy transfer profile with an O(32 MB) transient. Blocks are laid
        // out in insertion order, so consecutive hp[] entries form contiguous device spans. Timed: concat -> g_hp[1]
        // (host staging), H2D flushes -> g_res_t[0] (transfer).
        if (total) {
            const double _tc = g_res_prof ? gemm_now() : 0.0;
            double th = 0.0;
            std::size_t cap = 4u << 20; // 4M doubles = 32 MB host staging cap
            for (std::size_t k = 0; k < hp.size(); ++k)
                cap = std::max(cap, static_cast<std::size_t>(hs[k])); // a block must fit
            std::vector<double> stage(cap);
            std::size_t filled = 0, span_off = 0;
            auto flush = [&] {
                if (!filled)
                    return;
                const double _th = g_res_prof ? gemm_now() : 0.0;
                check_gpu(cudaMemcpy(d + span_off, stage.data(), filled * sizeof(double), cudaMemcpyHostToDevice),
                          "ctx H2D");
                if (g_res_prof)
                    th += gemm_now() - _th;
                filled = 0;
            };
            for (std::size_t k = 0; k < hp.size(); ++k) {
                const std::size_t sz = static_cast<std::size_t>(hs[k]);
                if (off[hp[k]] < up_total)
                    continue; // already on the device (incremental)
                if (filled && filled + sz > cap)
                    flush();
                if (filled == 0)
                    span_off = off[hp[k]];
                std::copy(hp[k], hp[k] + sz, stage.begin() + filled);
                filled += sz;
            }
            flush();
            if (g_res_prof) {
                g_hp[1] += gemm_now() - _tc - th;
                g_res_t[0] += th;
            }
        }
        up_total = total;
        uploaded = true;
    }
    // Device-resident stash: size+zero the buffer, then a producer fills it in place (D2D) and
    // register_resident maps host block ptrs to offsets. uploaded=true so device()/finalize() do no H2D.
    void alloc_resident(std::size_t doubles) {
        if (parked) { // its device buffer is gone (park freed it): allocate afresh
            parked = false;
            std::vector<double>().swap(hpark);
            cap = 0;
        }
        if (doubles > cap) {
            gpu_free(d);
            check_gpu(gpu_malloc(&d, (doubles ? doubles : 1) * sizeof(double), tag), "ctx alloc_resident");
            cap = doubles;
        }
        if (doubles)
            check_gpu(cudaMemset(d, 0, doubles * sizeof(double)), "ctx zero stash");
        total = doubles;
        off.clear();
        tr_keys.clear();
        clear_ids();
        hp.clear();
        hs.clear();
        up_total = doubles;
        uploaded = true; // filled externally via D2D + register_resident — no host concat / H2D
    }
    void register_resident(const double* host, const OperandId& id, std::size_t o, bool tr) {
        off[host] = o;
        if (tr)
            tr_keys.insert(host);
        else
            tr_keys.erase(host); // a key that used to name a transposed slot no longer does
        name(host, id, o, tr);
    }
    void release_buffer() {
        reset();
        gpu_free(d);
        d = nullptr;
        cap = 0;
    } // free the device stash entirely
    const double* device(const OperandHandle& h, bool* transposed) const {
        const Hit x = resolve(h, true);
        if (transposed)
            *transposed = x ? x.tr : false;
        return x ? x.at->d + x.off : nullptr;
    }
    // One region's slot of h (the region holds no parent).
    const double* region_lookup(const OperandHandle& h, bool* transposed) const {
        const bool idkey = by_id(h);
        Hit a;
        if (own_key(this, h, idkey, a))
            a.at = this;
        if (rcheck().mode) {
            Hit p, i;
            if (own_ptr(this, h.host, p))
                p.at = this;
            if (h.id.named() && own_id(this, h.id, i, h.off))
                i.at = this;
            check_region(h, p, i);
        }
        if (transposed)
            *transposed = a ? a.tr : false;
        return a ? d + a.off : nullptr;
    }
    // check() for a lookup in one region.
    void check_region(const OperandHandle& h, Hit p, Hit i) const {
        p.pos = p ? 0 : -1;
        i.pos = i ? 0 : -1;
        ResidCheck& rc = rcheck();
        if (rc.rank < 0)
            rc.rank = compop_mpi().rank;
        if (!h.id.named() || h.off != 0) {
            check(h, p, i);
            return;
        }
        const auto gi = ghost.find(h.id);
        ++rc.lookups;
        if (gi != ghost.end() && !p) {
            ++rc.ghost[static_cast<int>(gi->second.site)];
            if (gi->second.pending)
                ++rc.ghost_pending[static_cast<int>(gi->second.site)];
        }
        if ((p && i && p.off == i.off && p.tr == i.tr) || (!p && !i)) {
            if (!(!p && gi != ghost.end()))
                ++rc.agree;
            return;
        }
        if (!p) {
            ++rc.id_only_live;
            if (rc.note())
                std::fprintf(stderr,
                             "[resid-check] rank %d id-only-live %s in a region\n",
                             rc.rank,
                             to_string(h.id).c_str());
            return;
        }
        ++rc.mismatch;
        std::fprintf(stderr,
                     "[resid-check] rank %d MISMATCH %s in a region: pointer off %zu tr %d, id %s\n",
                     rc.rank,
                     to_string(h.id).c_str(),
                     p.off,
                     p.tr ? 1 : 0,
                     i ? std::to_string(i.off).c_str() : "missing");
        if (rc.mode == 1)
            std::abort();
    }
};
GpuBondCtx::Impl* GpuBondCtx::Impl::cd = nullptr;
GpuBondCtx::Impl* GpuBondCtx::Impl::ab = nullptr;
std::mutex GpuBondCtx::Impl::reg_mtx;
std::unordered_set<GpuBondCtx::Impl*> GpuBondCtx::Impl::live;
GpuBondCtx::GpuBondCtx() : impl_(new Impl) {}
GpuBondCtx::~GpuBondCtx() {
    delete impl_;
}
void GpuBondCtx::reset() {
    impl_->reset();
}
void GpuBondCtx::add(const std::vector<OperandHandle>& b) {
    impl_->add(b);
}
void GpuBondCtx::add(const std::vector<const double*>& b, const std::vector<int>& s) {
    std::vector<OperandHandle> h(b.size());
    for (std::size_t i = 0; i < b.size(); ++i)
        h[i] = {b[i], s[i], false, OperandId{}, 0};
    impl_->add(h);
}
void GpuBondCtx::ensure_uploaded() const {
    impl_->finalize();
}
void GpuBondCtx::alloc_resident(std::size_t doubles) {
    impl_->alloc_resident(doubles);
}
double* GpuBondCtx::stash_buffer() {
    return impl_->d;
}
void GpuBondCtx::register_resident(const double* host, const OperandId& id, std::size_t o, bool transposed) {
    impl_->register_resident(host, id, o, transposed);
}
void GpuBondCtx::register_resident(const double* host, std::size_t o, bool transposed) {
    impl_->register_resident(host, OperandId{}, o, transposed);
}
void GpuBondCtx::set_parent(const GpuBondCtx* p) {
    impl_->parent = p ? p->impl_ : nullptr;
}
namespace {
GpuBondCtx* g_cd_owner = nullptr;
} // namespace
void GpuBondCtx::set_cd(GpuBondCtx* ctx) {
    Impl::cd = ctx ? ctx->impl_ : nullptr;
    g_cd_owner = ctx;
}
GpuBondCtx* compop_cd_ctx_get() {
    return g_cd_owner;
}
bool compop_cd_region_empty() {
    return !g_cd_owner || g_cd_owner->resident_bytes() == 0;
}
std::size_t compop_cd_region_bytes() {
    return g_cd_owner ? g_cd_owner->resident_bytes() : 0;
}
void compop_cd_region_release() {
    if (g_cd_owner)
        g_cd_owner->release_buffer();
}
void compop_cd_ctx_set(GpuBondCtx* ctx) {
    GpuBondCtx::set_cd(ctx);
}
const double* GpuBondCtx::cd_lookup(const OperandHandle& h, bool* transposed) {
    if (transposed)
        *transposed = false;
    Impl* cd = Impl::cd;
    return cd ? cd->region_lookup(h, transposed) : nullptr;
}
const double* compop_cd_lookup(const OperandHandle& h, bool* transposed) {
    return GpuBondCtx::cd_lookup(h, transposed);
}
GpuBondCtx* g_ab_owner = nullptr;
void GpuBondCtx::set_ab(GpuBondCtx* ctx) {
    Impl::ab = ctx ? ctx->impl_ : nullptr;
    g_ab_owner = ctx;
}
std::size_t compop_ab_region_bytes() {
    return g_ab_owner ? g_ab_owner->resident_bytes() : 0;
}
void compop_ab_region_release() {
    if (g_ab_owner)
        g_ab_owner->release_buffer();
}
void compop_ab_ctx_set(GpuBondCtx* ctx) {
    GpuBondCtx::set_ab(ctx);
}
const double* GpuBondCtx::ab_lookup(const OperandHandle& h, bool* transposed) {
    if (transposed)
        *transposed = false;
    Impl* ab = Impl::ab;
    return ab ? ab->region_lookup(h, transposed) : nullptr;
}
const double* compop_ab_lookup(const OperandHandle& h, bool* transposed) {
    return GpuBondCtx::ab_lookup(h, transposed);
}
// Contract in residency.hpp: called by every producer of dying block data (block free, stubbing,
// hydration value swaps) so no live registry keeps a key a recycled allocation can false-hit.
void GpuBondCtx::purge_host_keys(const std::vector<const double*>& keys, PurgeSite site) {
    if (keys.empty())
        return;
    std::lock_guard<std::mutex> lk(Impl::reg_mtx);
    if (Impl::live.empty())
        return;
    const std::unordered_set<const double*> ks(keys.begin(), keys.end());
    for (Impl* im : Impl::live)
        im->purge(ks, site);
}
void compop_gpu_purge_host_keys(const std::vector<const double*>& keys, PurgeSite site) {
    GpuBondCtx::purge_host_keys(keys, site);
}
bool GpuBondCtx::empty() const {
    return impl_->off.empty();
}
void GpuBondCtx::release_buffer() {
    impl_->release_buffer();
}
const double* GpuBondCtx::device(const OperandHandle& h, bool* transposed) const {
    return impl_->device(h, transposed);
}
bool GpuBondCtx::has(const OperandHandle& h) const {
    return impl_->has(h);
}
double* GpuBondCtx::resident_base() const {
    return impl_->d;
}
std::size_t GpuBondCtx::resident_bytes() const {
    return impl_->parked ? 0 : impl_->cap * sizeof(double);
}
namespace {
GpuBondCtx* g_park_stash = nullptr;
bool g_park_planned = false;
} // namespace
// The host copy lives only while parked (freed by unpark): it adds to the solve's host footprint,
// never to the grow's, which runs after unpark.
void GpuBondCtx::park() {
    Impl& m = *impl_;
    if (m.parked || !m.d || m.cap == 0)
        return;
    m.hpark.resize(m.cap);
    check_gpu(cudaMemcpy(m.hpark.data(), m.d, m.cap * sizeof(double), cudaMemcpyDeviceToHost), "park D2H");
    check_gpu(gpu_free(m.d), "park free");
    m.d = nullptr;
    m.parked = true;
}
void GpuBondCtx::unpark() {
    Impl& m = *impl_;
    if (!m.parked)
        return;
    check_gpu(gpu_malloc(&m.d, m.cap * sizeof(double), m.tag), "unpark alloc");
    check_gpu(cudaMemcpy(m.d, m.hpark.data(), m.cap * sizeof(double), cudaMemcpyHostToDevice), "unpark H2D");
    std::vector<double>().swap(m.hpark);
    m.parked = false;
}
void compop_park_plan(bool park) {
    g_park_planned = park;
}
bool compop_park_planned() {
    return g_park_planned;
}
bool compop_park_fits(std::size_t bytes) {
    const double avail_mb = rss_mem_available_mb();
    const int local = std::max(1, compop_node_local_size());
    return avail_mb > 0.0 && static_cast<double>(bytes) / 1048576.0 <= 0.5 * avail_mb / local;
}
void GpuBondCtx::set_mem_tag(MemTag tag) {
    impl_->tag = tag;
}
bool GpuBondCtx::parked() const {
    return impl_->parked;
}
bool GpuBondCtx::has_own(const OperandHandle& h) const {
    return impl_->has_own(h);
}
void compop_park_stash_set(GpuBondCtx* ctx) {
    g_park_stash = ctx;
}
GpuBondCtx* compop_park_stash_get() {
    return g_park_stash;
}

} // namespace compop
