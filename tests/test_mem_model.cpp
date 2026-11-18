// The memory model: forecast sets per space and phase, the bond phase of the host sampler's phase
// paths, and the block shapes of a sweep that has not run yet.
//
// Usage: test_mem_model   (no args)

#include <string>

#include "compop/memory/extrapolate.hpp"
#include "compop/memory/forecast.hpp"
#include "compop/memory/report.hpp"
#include "test_util.hpp"

using namespace compop;

namespace {

MemPhase phase_of(const std::string& path) {
    MemPhase p = MemPhase::Count;
    if (!mem_phase_of_rss_path(path, &p))
        return MemPhase::Count;
    return p;
}

void forecast_spaces() {
    MemForecast f;
    f.add(MemTag::CdRegion, 100, MemPhase::Hydrate, MemPhase::Predict);
    f.add(MemTag::Davidson, 40, MemPhase::Davidson, MemPhase::Davidson);
    f.add_named(MemSpace::Host, "blocks", 1000, MemPhase::Hydrate, MemPhase::Grow);
    f.add_named(MemSpace::Disk, "blocks", 5000, MemPhase::Predict, MemPhase::Predict);
    f.add_host("measure", 7);
    f.add_named(MemSpace::Host, "empty", 0, MemPhase::Hydrate, MemPhase::Grow); // dropped
    CHECK(f.phase_bytes(MemPhase::Davidson) == 140);
    CHECK(f.phase_bytes(MemPhase::Grow) == 100);
    CHECK(f.phase_tag_bytes(MemPhase::Davidson, MemTag::Davidson) == 40);
    CHECK(f.phase_space_bytes(MemPhase::Grow, MemSpace::Host) == 1000);
    CHECK(f.phase_space_bytes(MemPhase::Measure, MemSpace::Host) == 1007);
    CHECK(f.phase_space_bytes(MemPhase::Predict, MemSpace::Host) == 0);
    CHECK(f.phase_space_bytes(MemPhase::Predict, MemSpace::Disk) == 5000);
    CHECK(f.named_sets().size() == 3);
    CHECK(std::string(mem_space_name(MemSpace::Disk)) == "disk");
    // a parked set leaves the device for the solve
    f.add(MemTag::Stash, 30, MemPhase::Hydrate, MemPhase::Grow, MemFigure::Exact);
    f.move_to_host(MemTag::Stash, MemPhase::Davidson, MemPhase::Measure, "parked");
    CHECK(f.phase_tag_bytes(MemPhase::Matvec, MemTag::Stash) == 30);
    CHECK(f.phase_tag_bytes(MemPhase::Davidson, MemTag::Stash) == 0);
    CHECK(f.phase_tag_bytes(MemPhase::Grow, MemTag::Stash) == 30);
    CHECK(f.alive(MemPhase::Grow, MemTag::Stash) && !f.alive(MemPhase::Decimate, MemTag::Stash));
    CHECK(f.phase_tag_figure(MemPhase::Grow, MemTag::Stash) == MemFigure::Exact);
    CHECK(f.phase_space_bytes(MemPhase::Decimate, MemSpace::Host) == 30 + 1000);
    CHECK(f.phase_space_bytes(MemPhase::Grow, MemSpace::Host) == 1000);
    // a host copy freed once the device holds it again lives into the phase that brings it back
    f.add(MemTag::Stash, 50, MemPhase::Hydrate, MemPhase::Grow, MemFigure::Exact);
    f.move_to_host(MemTag::Stash, MemPhase::Davidson, MemPhase::Measure, "parked", MemPhase::Grow);
    CHECK(f.phase_tag_bytes(MemPhase::Grow, MemTag::Stash) == 80);
    CHECK(f.phase_space_bytes(MemPhase::Grow, MemSpace::Host) == 50 + 1000);
    f.clear();
    CHECK(f.sets().empty() && f.named_sets().empty() && !f.host_complete());
}

void rss_paths() {
    CHECK(phase_of("hydrate") == MemPhase::Hydrate);
    CHECK(phase_of("hydrate>ooc/ab-load") == MemPhase::Hydrate);
    CHECK(phase_of("plan") == MemPhase::Hydrate);
    CHECK(phase_of("plan>bond/hydrate_cd>cd/reduce") == MemPhase::Hydrate);
    CHECK(phase_of("plan>build/formPQ") == MemPhase::FormPQ);
    CHECK(phase_of("plan>build/formPQ>formPQ/form>bsmerge/pack") == MemPhase::FormPQ);
    CHECK(phase_of("plan>build/compS-form-gpu>compSg/form") == MemPhase::CompS);
    CHECK(phase_of("plan>build/sys") == MemPhase::CompS);
    CHECK(phase_of("plan>mvplan") == MemPhase::Matvec);
    CHECK(phase_of("davidson>mv/sigma-reduce") == MemPhase::Davidson);
    CHECK(phase_of("decimate>dec/eigh") == MemPhase::Decimate);
    CHECK(phase_of("measure/bond>measure/rdm-device") == MemPhase::Measure);
    CHECK(phase_of("grow>fap_exec") == MemPhase::Grow);
    CHECK(phase_of("predict") == MemPhase::Predict);
    CHECK(phase_of("su2/solve>plan") == MemPhase::Matvec);
    CHECK(phase_of("su2/solve>upload+form") == MemPhase::Matvec);
    CHECK(phase_of("su2/solve>davidson") == MemPhase::Davidson);
    CHECK(phase_of("su2/solve") == MemPhase::Davidson);
    CHECK(phase_of("su2/build_heff") == MemPhase::CompS);
    CHECK(phase_of("su2/decimate+grow") == MemPhase::Decimate);
    CHECK(phase_of("su2/decimate+grow>su2/grow/device") == MemPhase::Grow);
    CHECK(phase_of("su2/uncouple+measure") == MemPhase::Measure);
    CHECK(phase_of("su2/warmup") == MemPhase::Warmup);
    CHECK(phase_of("(idle)") == MemPhase::Count);
    CHECK(phase_of("run/teardown") == MemPhase::Count);
    CHECK(phase_of("measure/finish") == MemPhase::Count);
    CHECK(phase_of("ooc/ab-writer") == MemPhase::Count);
}

// N2 (14 electrons in 10 orbitals, singlet) and a P-cluster-sized chain.
void extrapolated_shapes() {
    CHECK(full_space_dim(4, SZ(4, 0), 1000) == 36); // C(4,2)^2
    CHECK(full_space_dim(4, SZ(3, 1), 1000) == 24); // C(4,2)·C(4,1)
    CHECK(full_space_dim(4, SZ(3, 0), 1000) == 0);  // odd N with even 2Sz
    CHECK(full_space_dim(73, SZ(72, 0), 8000) == 8000);
    // two orbitals at the left end of N2: every sector of two orbitals can be completed
    BlockShape L = conservative_block_shape('L', 2, 10, SZ(14, 0), 64);
    CHECK(L.orbs.size() == 2 && L.orbs[1] == 1);
    CHECK(L.dim() == 16);
    CHECK(L.secs.size() == 9);
    // seven orbitals at the right end: at least 14 - 6 electrons, at most max_bond per sector
    BlockShape R = conservative_block_shape('R', 7, 10, SZ(14, 0), 64);
    CHECK(R.orbs.front() == 3 && R.orbs.back() == 9);
    bool all_capped = true, enough = true;
    for (const SecRange& r : R.secs) {
        all_capped &= r.len <= 64;
        enough &= r.q.n >= 8;
    }
    CHECK(all_capped && enough);
    // the P-cluster middle: 289 sectors (Nα, Nβ in 20..36), the large ones capped
    BlockShape P = conservative_block_shape('L', 36, 73, SZ(114, 0), 8000);
    CHECK(P.secs.size() == 289);
    // scaled: the warm-up's sectors times max_bond / its dimension, capped; the conservative
    // block's other sectors at their conservative dimension
    BlockShape w;
    w.side = 'L';
    w.orbs = L.orbs;
    w.secs = {SecRange{SZ(2, 0), 0, 2}, SecRange{SZ(1, 1), 2, 1}, SecRange{SZ(3, 3), 3, 1}};
    const BlockShape sc = scaled_block_shape(w, 10, SZ(14, 0), 8);
    const auto len_of = [&](SZ q) {
        for (const SecRange& r : sc.secs)
            if (r.q == q)
                return r.len;
        return -1;
    };
    CHECK(sc.secs.size() == 9);    // every (Nα, Nβ) of two orbitals; (3, 3) does not exist there
    CHECK(len_of(SZ(2, 0)) == 4);  // 2·8/3 rounded up = 6, capped at C(2,1)^2 = 4
    CHECK(len_of(SZ(1, 1)) == 2);  // 1·8/3 rounded up = 3, capped at 2
    CHECK(len_of(SZ(1, -1)) == 2); // not in the warm-up: its conservative dimension
    CHECK(len_of(SZ(4, 0)) == 1);
    CHECK(sc.secs.back().start + sc.secs.back().len == sc.dim());
    ForecastMode m = ForecastMode::Off;
    CHECK(parse_forecast_mode("scaled", &m) && m == ForecastMode::Scaled);
    CHECK(!parse_forecast_mode("tight", &m));
}

} // namespace

int main() {
    forecast_spaces();
    rss_paths();
    extrapolated_shapes();
    return dmrg_test::summary();
}
