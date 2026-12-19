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

#include "compop/backend/device.hpp"
#include "compop/backend/transfer.hpp" // gpu_lane_download, gpu_upload_stage_* — the park and context copies
#include "compop/store/residency.hpp"
#include "compop/store/stack_layout.hpp"

#include "compop/backend/gpu/internal.cuh"
#include "compop/backend/gpu/util.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/util/rssmark.hpp"

#include "compop/backend/gpu/port.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace compop {

using namespace detail;

// Per-bond resident operator context: the bond's stored qop blocks uploaded once, shared by the matvec
// and the grow. Every block is known by its operand id: add() accumulates distinct blocks with their
// slots; the bulk H2D is lazy (on the first read after the last add) into a grow-only pooled buffer.
// reset() starts a new bond (buffer kept). device() returns the resident device ptr of a block, else
// nullptr.
struct GpuBondCtx::Impl {
    double* d = nullptr;
    MemTag tag = MemTag::BondCtx; // what the ledger books the device buffer under
    std::size_t cap = 0, total = 0;
    // A block's slot. adj: the slot also serves the adjoint view of its operator, transposed — the
    // hydrated cre/des region holds cre only, and des = creᵀ exactly (the grow's own invariant), so
    // the des keys resolve to the cre slots and half of the per-bond ~4·K·M² region, the one that
    // does not shrink with the rank count, is never allocated. Every consumer resolves stored
    // operators through one point per executor and XORs its per-operand transpose flag there (and
    // the operand's leading dimension is the other of its two dims).
    struct Slot {
        std::size_t off;
        bool adj;
    };
    std::unordered_map<OperandId, Slot, OperandIdHash> slots;
    // Blocks waiting for the upload: the host buffer, its slot and its length.
    struct Pending {
        const double* host;
        std::size_t off;
        std::size_t n;
    };
    std::vector<Pending> pending;
    bool uploaded = false;
    // Whether the device buffer sits in `hpark` (park()).
    bool parked = false;
    // Left uninitialized: the download writes every element.
    std::unique_ptr<double[]> hpark;
    // Doubles already on the device (a prefix of the layout), for the incremental finalize.
    std::size_t up_total = 0;
    // Cross-bond chaining: a fallback ctx = the predecessor block's resident stash. add() skips
    // blocks already resident there (they are not re-uploaded), and device() falls back to it — so
    // grow(b+1)'s projection references grow(b)'s device-resident A,B instead of re-staging and
    // re-uploading them (renormalized operators stay on the GPU across bonds).
    Impl* parent = nullptr;
    // The stacked layouts of the A/B in the buffer (set_stack).
    struct Stack {
        BlockId blk;
        std::size_t base;
        std::shared_ptr<const StackLayout> layout;
    };
    std::vector<Stack> stacks;
    // The run's last-resort contexts (the per-bond distributed cre/des region and the frozen side's
    // A/B window, compop_residency()): every chain ends there, so the regions need no per-call-site
    // wiring. Guarded against self-lookup.
    static const Impl* region(const GpuBondCtx* c) { return c ? c->impl_ : nullptr; }
    ~Impl() { gpu_free(d); }
    void reset() {
        slots.clear();
        stacks.clear();
        pending.clear();
        total = 0;
        uploaded = false;
        parked = false; // a parked copy is dropped with the registry it belonged to
        hpark.reset();
        up_total = 0;
    }
    // ---- resolution: this context, its parent chain, then the run's regions ---------------
    struct Hit {
        const Impl* at = nullptr;
        std::size_t off = 0;
        bool tr = false;
        explicit operator bool() const { return at != nullptr; }
    };
    // Walk the chain, then (at its tail) the cre/des and the A/B regions; own(c, region, hit) tests
    // one context.
    template <class Own>
    Hit walk(Own&& own) const {
        const Impl* c = this;
        for (;;) {
            Hit h;
            if (own(c, false, h)) {
                h.at = c;
                return h;
            }
            if (!c->parent)
                break;
            c = c->parent;
        }
        const Residency& res = compop_residency();
        for (const Impl* rg : {region(res.cd), region(res.ab)}) {
            if (!rg || rg == c)
                continue;
            Hit h;
            if (own(rg, true, h)) {
                h.at = rg;
                return h;
            }
        }
        return Hit{};
    }
    // The slot of h in context c: its own, or the slot of its operator's plain view that serves the
    // adjoint (transposed). A row slice starts h.off elements into its block's slot; a transposed
    // slot holds no row slice. An anonymous handle is in no registry.
    static bool own(const Impl* c, const OperandHandle& h, Hit& x) {
        if (!h.id.named())
            return false;
        auto it = c->slots.find(h.id);
        if (it != c->slots.end()) {
            x.off = it->second.off + static_cast<std::size_t>(h.off);
            x.tr = false;
            return true;
        }
        if (stacked_slot(c, h, x))
            return true;
        if (!(h.id.op.view & kViewAdj) || h.off != 0)
            return false;
        OperandId plain = h.id;
        plain.op.view = static_cast<std::uint8_t>(plain.op.view & ~kViewAdj);
        plain.bra = h.id.ket;
        plain.ket = h.id.bra;
        it = c->slots.find(plain);
        if (it == c->slots.end() || !it->second.adj)
            return false;
        x.off = it->second.off;
        x.tr = true;
        return true;
    }
    // The slot of an A/B block of a block whose A/B sit here in a stacked layout (set_stack): its offset in
    // the layout, no registry entry.
    static bool stacked_slot(const Impl* c, const OperandHandle& h, Hit& x) {
        const OpId& op = h.id.op;
        if (c->stacks.empty() || op.view != kViewPlain || (op.fam != Fam::A && op.fam != Fam::B))
            return false;
        for (const Stack& st : c->stacks) {
            if (!(st.blk == op.blk))
                continue;
            const long o = st.layout->offset(op.fam == Fam::A ? OpKind::A : OpKind::B,
                                             {op.key[0], op.key[1], op.key[2], op.key[3]},
                                             h.id.bra,
                                             h.id.ket);
            if (o < 0)
                return false;
            x.off = st.base + static_cast<std::size_t>(o) + static_cast<std::size_t>(h.off);
            x.tr = false;
            return true;
        }
        return false;
    }
    // The handle's slot along the walk. bind: the contexts are read (a parked one throws, pending
    // uploads go up first).
    Hit resolve(const OperandHandle& h, bool bind) const {
        return walk([&](const Impl* c, bool region, Hit& x) {
            if (bind && !region) {
                if (c->parked)
                    throw std::runtime_error("GpuBondCtx: a parked context was read before unpark()");
                const_cast<Impl*>(c)->finalize();
            }
            return own(c, h, x);
        });
    }
    bool has(const OperandHandle& h) const { return static_cast<bool>(resolve(h, false)); }
    // Resident in the parent chain or, with no parent, in one of the run's regions.
    bool resident_elsewhere(const OperandHandle& h) const {
        return static_cast<bool>(walk([&](const Impl* c, bool, Hit& x) { return c != this && own(c, h, x); }));
    }
    // Registered in this context itself.
    bool has_own(const OperandHandle& h) const {
        Hit x;
        return own(this, h, x);
    }
    static void require_named(const OperandId& id) {
        if (!id.named())
            throw std::logic_error("GpuBondCtx: a block without an operand id cannot be registered");
    }
    void add(const std::vector<OperandHandle>& blocks) {
        for (const OperandHandle& b : blocks) {
            require_named(b.id);
            if (has_own(b))
                continue;
            if (resident_elsewhere(b))
                continue; // resident in the predecessor or a region → reference, no upload
            slots[b.id] = Slot{total, false};
            pending.push_back({b.host, total, static_cast<std::size_t>(b.size)});
            total += static_cast<std::size_t>(b.size);
        }
        uploaded = false;
    }
    void finalize() {
        if (uploaded)
            return;
        // Incremental: add() after a finalize (A/B uploaded for the forming, then the fresh P/Q
        // registered on top) only uploads the new tail; the already-uploaded prefix moves by D2D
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
        // Bounded staging, as in the matvec op upload: the pending blocks are laid out in insertion
        // order, so consecutive entries form contiguous device spans. They are packed into the upload
        // lane's pinned buffers, every thread copying a share of a buffer, and each full buffer goes
        // up asynchronously while the next one fills. A block larger than a buffer goes up on its
        // own. Timed: the host copies -> g_hp[1] (host staging), the copies' residual wait ->
        // g_res_t[0] (transfer).
        if (total) {
            const double _tc = g_res_prof ? gemm_now() : 0.0;
            double th = 0.0;
            const std::size_t cap = gpu_upload_stage_doubles();
            gpu_upload_stage_begin();
            std::vector<std::size_t> soff(pending.size());
            int sb = 0;
            for (std::size_t k0 = 0; k0 < pending.size();) {
                if (pending[k0].off < up_total) { // already on the device (incremental)
                    ++k0;
                    continue;
                }
                if (pending[k0].n > cap) {
                    const double _th = g_res_prof ? gemm_now() : 0.0;
                    check_gpu(cudaMemcpy(d + pending[k0].off,
                                         pending[k0].host,
                                         pending[k0].n * sizeof(double),
                                         cudaMemcpyHostToDevice),
                              "ctx H2D");
                    if (g_res_prof)
                        th += gemm_now() - _th;
                    ++k0;
                    continue;
                }
                std::size_t k1 = k0, filled = 0;
                while (k1 < pending.size() && pending[k1].n <= cap && filled + pending[k1].n <= cap
                       && (k1 == k0 || pending[k1].off == pending[k1 - 1].off + pending[k1 - 1].n)) {
                    soff[k1] = filled;
                    filled += pending[k1].n;
                    ++k1;
                }
                double* buf = gpu_upload_stage(sb);
                const long n0 = static_cast<long>(k0), n1 = static_cast<long>(k1);
#pragma omp parallel for schedule(dynamic, 16) if (n1 - n0 > 64)
                for (long k = n0; k < n1; ++k) {
                    const Pending& q = pending[static_cast<std::size_t>(k)];
                    std::copy(q.host, q.host + q.n, buf + soff[static_cast<std::size_t>(k)]);
                }
                gpu_upload_stage_issue(sb, d + pending[k0].off, filled);
                sb ^= 1;
                k0 = k1;
            }
            const double _th = g_res_prof ? gemm_now() : 0.0;
            gpu_upload_stage_drain();
            if (g_res_prof) {
                th += gemm_now() - _th;
                g_hp[1] += gemm_now() - _tc - th;
                g_res_t[0] += th;
            }
        }
        up_total = total;
        uploaded = true;
    }
    // Device-resident stash: size+zero the buffer, then a producer fills it in place (D2D) and
    // register_resident maps block ids to offsets. uploaded=true so device()/finalize() do no H2D.
    void alloc_resident(std::size_t doubles) {
        if (parked) { // its device buffer is gone (park freed it): allocate afresh
            parked = false;
            hpark.reset();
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
        slots.clear();
        stacks.clear();
        pending.clear();
        up_total = doubles;
        uploaded = true; // filled externally via D2D + register_resident — no host concat / H2D
    }
    void register_resident(const OperandId& id, std::size_t o, bool adjoint) {
        require_named(id);
        slots[id] = Slot{o, adjoint};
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
        Hit a;
        const bool hit = own(this, h, a);
        if (transposed)
            *transposed = hit && a.tr;
        return hit ? d + a.off : nullptr;
    }
};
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
void GpuBondCtx::ensure_uploaded() const {
    impl_->finalize();
}
void GpuBondCtx::ensure_chain_uploaded() const {
    for (Impl* c = impl_; c; c = c->parent)
        if (!c->parked)
            c->finalize();
}
void GpuBondCtx::alloc_resident(std::size_t doubles) {
    impl_->alloc_resident(doubles);
}
double* GpuBondCtx::stash_buffer() {
    return impl_->d;
}
void GpuBondCtx::register_resident(const OperandId& id, std::size_t o, bool adjoint) {
    impl_->register_resident(id, o, adjoint);
}
void GpuBondCtx::set_parent(const GpuBondCtx* p) {
    impl_->parent = p ? p->impl_ : nullptr;
}
void GpuBondCtx::set_cd(GpuBondCtx* ctx) {
    compop_residency().cd = ctx;
}
GpuBondCtx* compop_cd_ctx_get() {
    return compop_residency().cd;
}
bool compop_cd_region_empty() {
    const GpuBondCtx* cd = compop_residency().cd;
    return !cd || cd->resident_bytes() == 0;
}
std::size_t compop_cd_region_bytes() {
    const GpuBondCtx* cd = compop_residency().cd;
    return cd ? cd->resident_bytes() : 0;
}
void compop_cd_region_release() {
    if (GpuBondCtx* cd = compop_residency().cd)
        cd->release_buffer();
}
void compop_cd_ctx_set(GpuBondCtx* ctx) {
    GpuBondCtx::set_cd(ctx);
}
const double* GpuBondCtx::cd_lookup(const OperandHandle& h, bool* transposed) {
    if (transposed)
        *transposed = false;
    const GpuBondCtx* cd = compop_residency().cd;
    return cd ? cd->impl_->region_lookup(h, transposed) : nullptr;
}
const double* compop_cd_lookup(const OperandHandle& h, bool* transposed) {
    return GpuBondCtx::cd_lookup(h, transposed);
}
void GpuBondCtx::set_ab(GpuBondCtx* ctx) {
    compop_residency().ab = ctx;
}
std::size_t compop_ab_region_bytes() {
    const GpuBondCtx* ab = compop_residency().ab;
    return ab ? ab->resident_bytes() : 0;
}
void compop_ab_region_release() {
    if (GpuBondCtx* ab = compop_residency().ab)
        ab->release_buffer();
}
void compop_ab_ctx_set(GpuBondCtx* ctx) {
    GpuBondCtx::set_ab(ctx);
}
const double* GpuBondCtx::ab_lookup(const OperandHandle& h, bool* transposed) {
    if (transposed)
        *transposed = false;
    const GpuBondCtx* ab = compop_residency().ab;
    return ab ? ab->impl_->region_lookup(h, transposed) : nullptr;
}
const double* compop_ab_lookup(const OperandHandle& h, bool* transposed) {
    return GpuBondCtx::ab_lookup(h, transposed);
}
bool GpuBondCtx::empty() const {
    return impl_->slots.empty() && impl_->stacks.empty();
}
void GpuBondCtx::set_stack(const BlockId& blk, std::shared_ptr<const StackLayout> layout, std::size_t base) {
    impl_->stacks.push_back(Impl::Stack{blk, base, std::move(layout)});
}
const double* GpuBondCtx::stacked(const BlockId& blk,
                                  OpKind kind,
                                  const std::array<int, 4>& key,
                                  const StackClass** cls) const {
    const Impl::Hit h = impl_->walk([&](const Impl* c, bool region, Impl::Hit& x) {
        for (const Impl::Stack& st : c->stacks) {
            if (!(st.blk == blk))
                continue;
            const long m = st.layout->member_offset(kind, key, cls);
            if (m < 0)
                return false;
            if (!region && c->parked)
                throw std::runtime_error("GpuBondCtx: a parked context was read before unpark()");
            x.off = st.base + static_cast<std::size_t>(m);
            return true;
        }
        return false;
    });
    return h ? h.at->d + h.off : nullptr;
}
const double* GpuBondCtx::stacked_class(const BlockId& blk, OpKind kind, int s, int t, const StackClass** cls) const {
    const Impl::Hit h = impl_->walk([&](const Impl* c, bool region, Impl::Hit& x) {
        for (const Impl::Stack& st : c->stacks) {
            if (!(st.blk == blk))
                continue;
            const StackClass* k = st.layout->find_class(kind, s, t);
            if (!k)
                return false;
            if (!region && c->parked)
                throw std::runtime_error("GpuBondCtx: a parked context was read before unpark()");
            if (cls)
                *cls = k;
            x.off = st.base + k->base;
            return true;
        }
        return false;
    });
    return h ? h.at->d + h.off : nullptr;
}
bool GpuBondCtx::holds(const double* d) const {
    return impl_->d && d >= impl_->d && d < impl_->d + impl_->cap;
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
// The host copy lives only while parked (freed by unpark): it adds to the solve's host footprint,
// never to the grow's, which runs after unpark.
void GpuBondCtx::park() {
    Impl& m = *impl_;
    if (m.parked || !m.d || m.cap == 0)
        return;
    m.hpark.reset(new double[m.cap]);
    gpu_lane_download(m.hpark.get(), m.d, m.cap);
    check_gpu(gpu_free(m.d), "park free");
    m.d = nullptr;
    m.parked = true;
}
void GpuBondCtx::unpark() {
    Impl& m = *impl_;
    if (!m.parked)
        return;
    check_gpu(gpu_malloc(&m.d, m.cap * sizeof(double), m.tag), "unpark alloc");
    // A pageable copy: in this direction it is faster than a copy through the pinned lane.
    check_gpu(cudaMemcpy(m.d, m.hpark.get(), m.cap * sizeof(double), cudaMemcpyHostToDevice), "unpark H2D");
    m.hpark.reset();
    m.parked = false;
}
void compop_park_plan(bool park) {
    compop_residency().park_planned = park;
}
bool compop_park_planned() {
    return compop_residency().park_planned;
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
    compop_residency().park_stash = ctx;
}
GpuBondCtx* compop_park_stash_get() {
    return compop_residency().park_stash;
}

} // namespace compop
