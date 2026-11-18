#include "compop/backend/device.hpp"
#include "compop/store/residency.hpp"

#include "compop/backend/gpu/internal.cuh"
#include "compop/backend/gpu/util.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/util/rssmark.hpp"

#include "compop/backend/gpu/port.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace compop {

using namespace detail;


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
                if (!id_off.count(id))
                    ghost[id] = Ghost{site, pending};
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
    bool has(const double* h) const { // resident here (own off) or in the parent chain — no finalize
        if (off.count(h) != 0 || (parent && parent->has(h)))
            return true;
        if (parent)
            return false; // the process-wide regions are checked once, at the chain tail
        return (cd && cd != this && cd->off.count(h) != 0) || (ab && ab != this && ab->off.count(h) != 0);
    }
    // Resident in the parent chain or, with no parent, in a process-wide region.
    bool resident_elsewhere(const double* h) const {
        if (parent)
            return parent->has(h);
        return (cd && cd != this && cd->off.count(h) != 0) || (ab && ab != this && ab->off.count(h) != 0);
    }
    // Whether the slot at offset o holds its block on the device (filled in place, or uploaded).
    bool uploaded_slot(std::size_t o) const { return o < up_total; }
    void add(const std::vector<OperandHandle>& blocks) {
        for (const OperandHandle& b : blocks) {
            if (off.count(b.host))
                continue;
            if (resident_elsewhere(b.host))
                continue; // resident in the predecessor or a region → reference, no upload
            off.emplace(b.host, total);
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
    const double* device(const double* host, bool* transposed = nullptr) {
        if (parked)
            throw std::runtime_error("GpuBondCtx: a parked context was read before unpark()");
        if (transposed)
            *transposed = false;
        finalize();
        auto it = off.find(host);
        if (it != off.end()) {
            if (transposed)
                *transposed = tr_keys.count(host) != 0;
            return d + it->second;
        }
        if (parent)
            return parent->device(host, transposed); // the predecessor's resident stash
        // Chain end: the process-wide regions (distributed cre/des, frozen-side A/B). Both are
        // filled externally (no finalize) and checked once, at the tail of the parent chain.
        for (Impl* rg : {cd, ab}) {
            if (!rg || rg == this)
                continue;
            auto ic = rg->off.find(host);
            if (ic != rg->off.end()) {
                if (transposed)
                    *transposed = rg->tr_keys.count(host) != 0;
                return rg->d + ic->second;
            }
        }
        return nullptr;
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
const double* GpuBondCtx::cd_lookup(const double* h, bool* transposed) {
    if (transposed)
        *transposed = false;
    Impl* cd = Impl::cd;
    if (!cd)
        return nullptr;
    auto it = cd->off.find(h);
    if (it == cd->off.end())
        return nullptr;
    if (transposed)
        *transposed = cd->tr_keys.count(h) != 0;
    return cd->d + it->second;
}
const double* compop_cd_lookup(const double* h, bool* transposed) {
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
const double* GpuBondCtx::ab_lookup(const double* h, bool* transposed) {
    if (transposed)
        *transposed = false;
    Impl* ab = Impl::ab;
    if (!ab)
        return nullptr;
    auto it = ab->off.find(h);
    if (it == ab->off.end())
        return nullptr;
    if (transposed)
        *transposed = ab->tr_keys.count(h) != 0;
    return ab->d + it->second;
}
const double* compop_ab_lookup(const double* h, bool* transposed) {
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
const double* GpuBondCtx::device(const double* host) const {
    return impl_->device(host);
}
const double* GpuBondCtx::device(const double* host, bool* transposed) const {
    return impl_->device(host, transposed);
}
bool GpuBondCtx::has(const double* host) const {
    return impl_->has(host);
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
bool GpuBondCtx::has_own(const double* host) const {
    return impl_->off.count(host) != 0;
}
void compop_park_stash_set(GpuBondCtx* ctx) {
    g_park_stash = ctx;
}
GpuBondCtx* compop_park_stash_get() {
    return g_park_stash;
}

} // namespace compop
