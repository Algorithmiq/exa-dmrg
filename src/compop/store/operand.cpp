#include "compop/store/operand.hpp"

#include "compop/backend/device.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/core/blocksparse.hpp"
#include "compop/memory/query.hpp"
#include "compop/store/residency.hpp"
#include "compop/util/config.hpp"

#include <stdexcept>
#include <string>

namespace compop {

const char* purge_site_name(PurgeSite s) {
    switch (s) {
        case PurgeSite::StubForeign:
            return "bs_to_stub";
        case PurgeSite::HostHydrate:
            return "host_hydrate";
        case PurgeSite::SpillAb:
            return "spill_ab";
        case PurgeSite::LoadAb:
            return "load_ab";
        case PurgeSite::FreeL:
            return "free_l";
        case PurgeSite::FreeR:
            return "free_r";
        case PurgeSite::SweepOverwrite:
            return "sweep_overwrite";
        case PurgeSite::WarmupOverwrite:
            return "warmup_overwrite";
    }
    return "?";
}

OperandHandle operand_handle(const BlockSparseOp& op, int x) {
    return {op.blk[static_cast<std::size_t>(x)].data().data(),
            static_cast<long>(op.brows(x)) * op.bcols(x),
            op.shell(),
            operand_id(op, x)};
}

namespace {
[[noreturn]] void stub_miss(const OperandHandle& h) {
    throw std::runtime_error("operand resolution: a stub block (" + std::to_string(h.size)
                             + " elements, the host holds only its diagonal) is in no resident set and not "
                               "formed, so it cannot be uploaded");
}
} // namespace

OperandResolver::OperandResolver(const GpuBondCtx* ctx, bool streamed) : ctx_(ctx), streamed_(streamed) {}

OperandLoc OperandResolver::probe(const OperandHandle& h, bool formed) const {
    return resolve(h, formed, false);
}

OperandLoc OperandResolver::locate(const OperandHandle& h, bool formed) const {
    return resolve(h, formed, true);
}

OperandLoc OperandResolver::resolve(const OperandHandle& h, bool formed, bool bind) const {
    OperandLoc l;
    if (formed) {
        l.site = OperandSite::Formed;
        return l;
    }
    if ((l.dev = compop_cd_lookup(h, &l.transposed))) {
        l.site = OperandSite::CdRegion;
        return l;
    }
    if (streamed_ && compop_cd_stream_slot(h, &l.stream_off, &l.stream_n, &l.transposed)) {
        l.site = OperandSite::CdStream;
        return l;
    }
    if (ctx_ && (bind ? (l.dev = ctx_->device(h, &l.transposed)) != nullptr : ctx_->has(h))) {
        l.site = OperandSite::BondCtx;
        return l;
    }
    if ((l.dev = compop_ab_lookup(h, &l.transposed))) {
        l.site = OperandSite::AbRegion;
        return l;
    }
    if (h.stub && h.size > 1) // a one-element stub holds the whole block
        stub_miss(h);
    l.transposed = false;
    return l;
}

bool operand_in_ab_region(const OperandHandle& h) {
    return compop_ab_lookup(h) != nullptr;
}

bool resolves_by_id(const OperandHandle& h) {
    return h.id.named() && h.off == 0;
}

CdRegionFate cd_region_fate() {
    CdRegionFate f;
    f.bytes = compop_mpi().size > 1 && compop_cfg().cd_release != 0 ? compop_cd_region_bytes() : 0;
    f.forced = compop_cfg().cd_release == 1;
    f.by_size = f.bytes * 8 >= mem_device_total();
    return f;
}

} // namespace compop
