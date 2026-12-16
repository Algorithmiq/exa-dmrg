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

// compop_gemm_replay: replays the matvec GEMMs of a COMPOP_GEMM_DUMP file on one GPU exactly as the
// device executor issues them, reports their shapes and achieved rates, and times variants of the
// issue on the same shapes: other lane counts, grouped GEMMs, stacked sector blocks (freely, and as a
// channel-interleaved band layout realizes them), the other contraction order, cuTENSOR block-sparse
// contractions, cuBLASLt with an algorithm search per shape, strided batched GEMMs, and the batching
// of transposed twin runs.
//
//   compop_gemm_replay <file.gdump> [--reps N] [--device D] [--only v1,v2,...] [--csv prefix]
//                      [--peak-tf 67] [--bw-tbs 4.0] [--op-cap-gb 40] [--term-units 128] [--lt-top 16]
//
// Variants (--only): base, sync, micro, bound, graph, lanes, single, grouped, resched, prune, stack, order, cutensor,
// term, lt, strided, keys, twins, sigma, presum. The default runs all of them but lt, strided, keys, twins, sigma (the
// executor's fused issue alone, for quick timings and profiles) and presum (the pre-sums as the executor launches
// them). COMPOP_REPLAY_TILE_STATS=1 prints, per tile program of the fused issue, its tiles and steps and how long it
// would take on 528 block slots against an even share.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "compop/backend/gemm_replay.hpp"
#include "compop/matvec/gemm_dump.hpp"

namespace {

using compop::GemmDump;
namespace rp = compop::replay;

// The replay buffers: Ψ, U, V, the operands, the rolling window, a scratch buffer for the reads
// of stacked variants and σ.
enum : int { kPsi = 0, kU, kV, kOp, kWin, kScr, kSig, kNBuf };

struct Args {
    std::string file;
    int reps = 5, device = 0, term_units = 128, lt_top = 16;
    bool check_overlap = false;
    std::set<std::string> only;
    std::string csv;
    double peak_tf = 67.0, bw_tbs = 4.0, op_cap_gb = 40.0;
    bool want(const char* v) const {
        static const std::set<std::string> opt_in{"lt", "strided", "keys", "twins", "sigma", "presum"};
        return only.empty() ? !opt_in.count(v) : only.count(v) > 0;
    }
};

// One GEMM for the replay's own scheduling, row-major as replay::Run.
struct Gemm {
    int color = 0;
    int ta = 0, tb = 0, m = 0, n = 0, k = 0, lda = 0, ldb = 0, ldc = 0;
    double alpha = 1.0;
    rp::Ref a, b, c;
    double flops() const { return 2.0 * m * n * k; }
};

double flops(const rp::Run& r) {
    return 2.0 * r.m * r.n * r.k * (r.hi - r.lo);
}
double flops(const rp::Program& p) {
    double f = 0;
    for (const rp::Step& s : p)
        for (const rp::Run& r : s.runs)
            f += flops(r);
    return f;
}

// The executor's batching (GemmScheduler, DeviceBatched): entries stably sorted by colour and
// shape, one run per equal key, the runs dealt round-robin to the lanes, a join at each colour
// change.
rp::Step schedule(std::vector<Gemm> g, int lanes, rp::Ref zero, long zero_len) {
    auto key = [](const Gemm& x) {
        return std::make_tuple(x.color, x.ta, x.tb, x.m, x.n, x.k, x.lda, x.ldb, x.ldc, x.alpha < 0 ? 1 : 0, x.alpha);
    };
    std::stable_sort(g.begin(), g.end(), [&](const Gemm& x, const Gemm& y) { return key(x) < key(y); });
    rp::Step s;
    s.zero = zero;
    s.zero_len = zero_len;
    for (std::size_t i = 0; i < g.size();) {
        std::size_t j = i;
        while (j < g.size() && key(g[j]) == key(g[i]))
            ++j;
        rp::Run r;
        const Gemm& x = g[i];
        r.ta = x.ta;
        r.tb = x.tb;
        r.m = x.m;
        r.n = x.n;
        r.k = x.k;
        r.lda = x.lda;
        r.ldb = x.ldb;
        r.ldc = x.ldc;
        r.alpha = x.alpha;
        r.overwrite = x.color == 0; // colour 0 is every slot's first writer, as in the executor
        const int idx = static_cast<int>(s.runs.size());
        r.lane = idx % std::max(1, lanes);
        r.join = idx > 0 && x.color != g[i - 1].color;
        r.lo = static_cast<int>(s.a.size());
        for (std::size_t e = i; e < j; ++e) {
            s.a.push_back(g[e].a);
            s.b.push_back(g[e].b);
            s.c.push_back(g[e].c);
        }
        r.hi = static_cast<int>(s.a.size());
        s.runs.push_back(r);
        i = j;
    }
    return s;
}

// The runs dealt to `lanes` lanes: round-robin, or longest-first onto the least loaded lane within
// each colour segment (the issue order follows).
rp::Program relane(const rp::Program& p, int lanes, bool balanced) {
    rp::Program q = p;
    for (rp::Step& s : q) {
        if (!balanced) {
            for (std::size_t r = 0; r < s.runs.size(); ++r)
                s.runs[r].lane = static_cast<int>(r) % lanes;
            continue;
        }
        std::vector<rp::Run> out;
        for (std::size_t r0 = 0; r0 < s.runs.size();) {
            std::size_t r1 = r0 + 1;
            while (r1 < s.runs.size() && !s.runs[r1].join)
                ++r1;
            std::vector<rp::Run> seg(s.runs.begin() + static_cast<long>(r0), s.runs.begin() + static_cast<long>(r1));
            const bool join = seg.front().join;
            std::stable_sort(seg.begin(), seg.end(), [](const rp::Run& x, const rp::Run& y) {
                return flops(x) > flops(y);
            });
            std::vector<double> load(static_cast<std::size_t>(lanes), 0.0);
            for (std::size_t i = 0; i < seg.size(); ++i) {
                const auto it = std::min_element(load.begin(), load.end());
                seg[i].lane = static_cast<int>(it - load.begin());
                *it += flops(seg[i]);
                seg[i].join = i == 0 && join;
            }
            out.insert(out.end(), seg.begin(), seg.end());
            r0 = r1;
        }
        s.runs = std::move(out);
    }
    return q;
}

// The dump in replay terms: the operand placement, the per-chunk window maps and the GEMM lists of
// both stages with their effective shapes.
struct Bond {
    GemmDump d;
    // Per operand: its offset in kOp (−1: rolling window).
    std::vector<long> op_off;
    std::vector<long> buf_len;
    bool op_wrapped = false;
    // Per chunk: window operand → offset.
    std::vector<std::unordered_map<int, long>> wmap;
    // Per stage and entry (dump order): its effective transpose and the stored operand's ld, and
    // whether the stored operand is the left factor.
    std::vector<int> g1_tb, g1_ld, g2_ta, g2_ld, g1_left, g2_left;
    // A chain runs in the other order (op(O^L) · Ψ first).
    bool other_order = false;
    std::vector<double> g1_alpha, g2_alpha;
    std::vector<int> g1_chunk, g2_chunk;

    rp::Ref opref(int op, int chunk) const {
        const std::size_t i = static_cast<std::size_t>(op);
        if (op_off[i] >= 0)
            return {kOp, op_off[i]};
        return {kWin, wmap[static_cast<std::size_t>(chunk)].at(op)};
    }
};

Bond load(const Args& a) {
    Bond b;
    b.d = compop::gemm_dump_read(a.file);
    const GemmDump& d = b.d;
    // Operands: every uploaded, formed or referenced block in one buffer, the rolling-window blocks
    // at their window offsets. Past the cap the operands wrap around (they alias).
    const long cap = static_cast<long>(a.op_cap_gb * 1e9 / 8);
    long tot = 0, biggest = 0;
    b.op_off.assign(d.ops.size(), 0);
    for (std::size_t i = 0; i < d.ops.size(); ++i) {
        if (!d.head.form_resident && d.ops[i].formed == 1) {
            b.op_off[i] = -1;
            continue;
        }
        biggest = std::max(biggest, static_cast<long>(d.ops[i].size));
        b.op_off[i] = tot;
        tot += d.ops[i].size;
    }
    long op_len = tot;
    if (tot > cap) {
        b.op_wrapped = true;
        op_len = std::max(cap, biggest);
        long at = 0;
        for (std::size_t i = 0; i < d.ops.size(); ++i) {
            if (b.op_off[i] < 0)
                continue;
            if (at + d.ops[i].size > op_len)
                at = 0;
            b.op_off[i] = at;
            at += d.ops[i].size;
        }
    }
    b.wmap.resize(d.chunks.size());
    for (std::size_t c = 0; c < d.chunks.size(); ++c)
        for (int w = d.chunks[c].w_lo; w < d.chunks[c].w_hi; ++w)
            b.wmap[c].emplace(d.win[static_cast<std::size_t>(w)].op, d.win[static_cast<std::size_t>(w)].off);
    b.buf_len.assign(kNBuf, 1);
    b.buf_len[kPsi] = d.head.total_psi;
    b.buf_len[kU] = d.head.total_U;
    b.buf_len[kV] = d.head.total_V;
    b.buf_len[kOp] = op_len;
    b.buf_len[kWin] = d.head.window_doubles;
    b.buf_len[kSig] = d.head.total_sig;
    // effective shapes from the runs
    b.g1_tb.assign(d.g1.size(), 0);
    b.g1_ld.assign(d.g1.size(), 0);
    b.g1_alpha.assign(d.g1.size(), 1.0);
    b.g1_chunk.assign(d.g1.size(), 0);
    b.g2_ta.assign(d.g2.size(), 0);
    b.g2_ld.assign(d.g2.size(), 0);
    b.g2_alpha.assign(d.g2.size(), 1.0);
    b.g2_chunk.assign(d.g2.size(), 0);
    b.g1_left.assign(d.g1.size(), 0);
    b.g2_left.assign(d.g2.size(), 1);
    for (std::size_t c = 0; c < d.chunks.size(); ++c) {
        for (int r = d.chunks[c].g1_lo; r < d.chunks[c].g1_hi; ++r) {
            const GemmDump::Run& run = d.g1run[static_cast<std::size_t>(r)];
            const int left = d.g1side[static_cast<std::size_t>(r)];
            b.other_order = b.other_order || left != 0;
            for (int e = run.lo; e < run.hi; ++e) {
                b.g1_left[static_cast<std::size_t>(e)] = left;
                b.g1_tb[static_cast<std::size_t>(e)] = run.trans;
                b.g1_ld[static_cast<std::size_t>(e)] = run.op_ld;
                b.g1_alpha[static_cast<std::size_t>(e)] = run.alpha;
                b.g1_chunk[static_cast<std::size_t>(e)] = static_cast<int>(c);
            }
        }
        for (int r = d.chunks[c].g2_lo; r < d.chunks[c].g2_hi; ++r) {
            const GemmDump::Run& run = d.g2run[static_cast<std::size_t>(r)];
            const int left = d.g2side[static_cast<std::size_t>(r)];
            b.other_order = b.other_order || left == 0;
            for (int e = run.lo; e < run.hi; ++e) {
                b.g2_left[static_cast<std::size_t>(e)] = left;
                b.g2_ta[static_cast<std::size_t>(e)] = run.trans;
                b.g2_ld[static_cast<std::size_t>(e)] = run.op_ld;
                b.g2_alpha[static_cast<std::size_t>(e)] = run.alpha;
                b.g2_chunk[static_cast<std::size_t>(e)] = static_cast<int>(c);
            }
        }
    }
    return b;
}

// The entry ranges of chunk c's stage (dump order).
std::pair<int, int> g1_range(const GemmDump& d, std::size_t c) {
    const GemmDump::Chunk& k = d.chunks[c];
    if (k.g1_lo >= k.g1_hi)
        return {0, 0};
    return {d.g1run[static_cast<std::size_t>(k.g1_lo)].lo, d.g1run[static_cast<std::size_t>(k.g1_hi - 1)].hi};
}
std::pair<int, int> g2_range(const GemmDump& d, std::size_t c) {
    const GemmDump::Chunk& k = d.chunks[c];
    if (k.g2_lo >= k.g2_hi)
        return {0, 0};
    return {d.g2run[static_cast<std::size_t>(k.g2_lo)].lo, d.g2run[static_cast<std::size_t>(k.g2_hi - 1)].hi};
}

// C = X · op(O), or op(O) · X when the stored operand O is the left factor; X is Ψ or U.
Gemm side_gemm(bool left, int t, int op_ld, int m, int n, int k, rp::Ref x, rp::Ref o) {
    Gemm g;
    g.m = m;
    g.n = n;
    g.k = k;
    g.ldc = n;
    if (left) {
        g.ta = t;
        g.lda = op_ld;
        g.ldb = n;
        g.a = o;
        g.b = x;
    }
    else {
        g.tb = t;
        g.lda = k;
        g.ldb = op_ld;
        g.a = x;
        g.b = o;
    }
    return g;
}
Gemm g1_gemm(const Bond& b, int e) {
    const std::size_t i = static_cast<std::size_t>(e);
    const GemmDump::G1& x = b.d.g1[i];
    Gemm g = side_gemm(b.g1_left[i] != 0,
                       b.g1_tb[i],
                       b.g1_ld[i],
                       x.rows,
                       x.cols,
                       x.k,
                       {kPsi, x.a_off},
                       b.opref(x.b_op, b.g1_chunk[i]));
    g.color = x.color;
    g.alpha = b.g1_alpha[i];
    g.c = {kU, x.u_off};
    return g;
}
Gemm g2_gemm(const Bond& b, int e) {
    const std::size_t i = static_cast<std::size_t>(e);
    const GemmDump::G2& x = b.d.g2[i];
    const int in = x.b_psi == 1 ? kPsi : (x.b_psi == 2 ? kV : kU); // Ψ, a pre-sum slot or a U slot
    Gemm g = side_gemm(b.g2_left[i] != 0,
                       b.g2_ta[i],
                       b.g2_ld[i],
                       x.rows,
                       x.cols,
                       x.k,
                       {in, x.b_off},
                       b.opref(x.a_op, b.g2_chunk[i]));
    g.color = x.color;
    g.alpha = b.g2_alpha[i];
    g.c = {kV, x.v_off};
    return g;
}

// The executor's own program: the dump's runs, lanes and joins, chunk by chunk.
rp::Program base_program(const Bond& b) {
    const GemmDump& d = b.d;
    rp::Program p;
    for (std::size_t c = 0; c < d.chunks.size(); ++c) {
        for (int stage = 0; stage < 2; ++stage) {
            // the batched issue overwrites with colour 0 as the executor does; the zero fill
            // serves the issue variants that add
            rp::Step s;
            s.zero = {stage ? kV : kU, 0};
            s.zero_len = stage ? d.chunks[c].v_used : d.chunks[c].u_used;
            const int rlo = stage ? d.chunks[c].g2_lo : d.chunks[c].g1_lo;
            const int rhi = stage ? d.chunks[c].g2_hi : d.chunks[c].g1_hi;
            const auto [e0, e1] = stage ? g2_range(d, c) : g1_range(d, c);
            for (int r = rlo; r < rhi; ++r) {
                const GemmDump::Run& x = (stage ? d.g2run : d.g1run)[static_cast<std::size_t>(r)];
                const bool left = (stage ? d.g2side : d.g1side)[static_cast<std::size_t>(r)] != 0;
                rp::Run run;
                run.ta = left ? x.trans : 0;
                run.tb = left ? 0 : x.trans;
                run.m = x.m;
                run.n = x.n;
                run.k = x.k;
                run.lda = left ? x.op_ld : x.k;
                run.ldb = left ? x.n : x.op_ld;
                run.ldc = x.n;
                run.alpha = x.alpha;
                run.overwrite = x.color == 0;
                run.lane = x.lane;
                run.join = x.join != 0;
                run.lo = x.lo - e0;
                run.hi = x.hi - e0;
                s.runs.push_back(run);
            }
            for (int e = e0; e < e1; ++e) {
                const Gemm g = stage ? g2_gemm(b, e) : g1_gemm(b, e);
                s.a.push_back(g.a);
                s.b.push_back(g.b);
                s.c.push_back(g.c);
            }
            p.push_back(std::move(s));
        }
    }
    return p;
}

// Stage 2 written straight into σ (Issue::Fused): every stage-2 entry whose V block a reduction adds
// to a σ block targets that block with the reduction's weight in its alpha (one product per target
// when a V block feeds several), so the products of one σ block add in the tile kernel and no V or
// reduction is left. The reductions of U slots and of Ψ and the pre-sums are no GEMMs and left out; a
// stage-2 entry no reduction reads is dropped. pre_inputs: keep the entries that read a pre-sum slot
// (its values are those V holds). ok is false when a reduction adds into a window of its block.
// distinct_u: every chunk's U slots past the chunks before (the U buffer holds them all).
rp::Program sigma_program(const Bond& b, bool pre_inputs, long& dropped, bool& ok, bool distinct_u = false) {
    const GemmDump& d = b.d;
    rp::Program p;
    dropped = 0;
    ok = true;
    long ushift = 0;
    const auto shift = [&](Gemm& g) {
        for (rp::Ref* r : {&g.a, &g.b, &g.c})
            if (r->buf == kU)
                r->off += ushift;
    };
    for (std::size_t c = 0; c < d.chunks.size(); ++c) {
        std::vector<Gemm> s1, s2;
        for (auto [e0, e1] = g1_range(d, c); e0 < e1; ++e0) {
            s1.push_back(g1_gemm(b, e0));
            shift(s1.back());
        }
        std::unordered_map<long, std::vector<std::pair<long, double>>> to; // V block → σ blocks, weights
        for (int r = d.chunks[c].red_lo; r < d.chunks[c].red_hi; ++r) {
            const GemmDump::RedRun& rr = d.redrun[static_cast<std::size_t>(r)];
            for (int e = rr.lo; e < rr.hi; ++e) {
                const GemmDump::Red& x = d.red[static_cast<std::size_t>(e)];
                if (x.from_u)
                    continue;
                ok = ok && static_cast<long>(x.rows) * x.cols == rr.len;
                to[x.v_off].push_back({rr.s_off, x.zeta});
            }
        }
        for (auto [e0, e1] = g2_range(d, c); e0 < e1; ++e0) {
            const GemmDump::G2& x = d.g2[static_cast<std::size_t>(e0)];
            const auto it = to.find(x.v_off);
            if (it == to.end() || (!pre_inputs && x.b_psi == 2)) {
                ++dropped;
                continue;
            }
            for (const auto& [s_off, zeta] : it->second) {
                Gemm g = g2_gemm(b, e0);
                g.color = 1; // every product adds into σ
                g.alpha *= zeta;
                g.c = {kSig, s_off};
                shift(g);
                s2.push_back(g);
            }
        }
        // the colours of a U slot add onto its zero fill; σ is zeroed once per pass, then every chunk adds
        p.push_back(schedule(std::move(s1), 1, {kU, ushift}, d.chunks[c].u_used));
        p.push_back(schedule(std::move(s2), 1, {kSig, 0}, c == 0 ? d.head.total_sig : 0));
        if (distinct_u)
            ushift += d.chunks[c].u_used;
    }
    return p;
}

// The same entries through the replay's scheduler: the check that it batches like the executor.
rp::Program resched_program(const Bond& b, int lanes) {
    const GemmDump& d = b.d;
    rp::Program p;
    for (std::size_t c = 0; c < d.chunks.size(); ++c) {
        std::vector<Gemm> s1, s2;
        for (auto [e0, e1] = g1_range(d, c); e0 < e1; ++e0)
            s1.push_back(g1_gemm(b, e0));
        for (auto [e0, e1] = g2_range(d, c); e0 < e1; ++e0)
            s2.push_back(g2_gemm(b, e0));
        p.push_back(schedule(std::move(s1), lanes, {kU, 0}, d.chunks[c].u_used));
        p.push_back(schedule(std::move(s2), lanes, {kV, 0}, d.chunks[c].v_used));
    }
    return p;
}

// Stacked sector blocks: the entries of one stage and colour that share the stored operand block
// (with its transpose, alpha and the other two dimensions) become one GEMM. When the operand is the
// right factor their rows are stacked (M = Σ m: the other factor's rows and the C rows); when it is
// the left factor their columns stand side by side (N = Σ n, as the k-root widening lays out
// columns). The other factor is read from a contiguous place in its buffer (or the scratch buffer
// past its end) and the output written to fresh places: the layout the engine would have to
// provide. Ψ-backed stage-2 entries are not stacked (their factor is a fixed Ψ block).
struct StackStats {
    // Entries before / GEMMs after.
    long in1 = 0, out1 = 0, in2 = 0, out2 = 0;
    // Stage 1: the Ψ a gather would copy.
    double gather_bytes = 0;
    // Scratch doubles the reads need.
    long scr = 0;
};

rp::Ref place(int buf, long off, long extent, long len, long& scr) {
    if (off + extent <= len)
        return {buf, off};
    if (extent <= len)
        return {buf, len - extent};
    scr = std::max(scr, extent);
    return {kScr, 0};
}

// One stage's entries stacked; left[i]: the stored operand is the left factor; fixed[i]: kept as is.
std::vector<Gemm> stack_stage(const Bond& b,
                              const std::vector<Gemm>& raw,
                              const std::vector<char>& left,
                              const std::vector<char>& fixed,
                              int cbuf,
                              bool stage1,
                              StackStats& ss) {
    using Key = std::tuple<int, int, int, long, int, int, int, int, double>;
    std::map<Key, std::vector<int>> grp;
    std::vector<Key> order;
    std::vector<Gemm> out;
    for (std::size_t i = 0; i < raw.size(); ++i) {
        const Gemm& g = raw[i];
        if (fixed[i]) {
            out.push_back(g);
            continue;
        }
        const Key key = left[i] ? Key{1, g.color, g.a.buf, g.a.off, g.ta, g.m, g.k, g.lda, g.alpha}
                                : Key{0, g.color, g.b.buf, g.b.off, g.tb, g.n, g.k, g.ldb, g.alpha};
        auto [it, fresh] = grp.try_emplace(key);
        if (fresh)
            order.push_back(key);
        it->second.push_back(static_cast<int>(i));
    }
    std::map<int, long> cur; // per colour: the next free output offset
    for (const Key& key : order) {
        const std::vector<int>& mem = grp[key];
        const Gemm& first = raw[static_cast<std::size_t>(mem.front())];
        Gemm g = first;
        long& at = cur[g.color];
        if (std::get<0>(key) == 0) {
            long M = 0;
            for (int i : mem)
                M += raw[static_cast<std::size_t>(i)].m;
            g.m = static_cast<int>(M);
            g.a = place(first.a.buf, first.a.off, M * g.k, b.buf_len[static_cast<std::size_t>(first.a.buf)], ss.scr);
            g.c = {cbuf, at};
            at += M * g.n;
            if (stage1 && mem.size() > 1)
                ss.gather_bytes += 16.0 * M * g.k;
        }
        else {
            long N = 0;
            for (int i : mem)
                N += raw[static_cast<std::size_t>(i)].n;
            g.n = static_cast<int>(N);
            g.ldb = static_cast<int>(N);
            g.ldc = static_cast<int>(N);
            g.b = place(first.b.buf, first.b.off, N * g.k, b.buf_len[static_cast<std::size_t>(first.b.buf)], ss.scr);
            g.c = {cbuf, at};
            at += N * g.m;
            if (stage1 && mem.size() > 1)
                ss.gather_bytes += 16.0 * N * g.k;
        }
        out.push_back(g);
    }
    return out;
}

rp::Program stack_program(const Bond& b, bool st1, bool st2, int lanes, StackStats& ss) {
    const GemmDump& d = b.d;
    rp::Program p;
    for (std::size_t c = 0; c < d.chunks.size(); ++c) {
        std::vector<Gemm> raw1, raw2;
        std::vector<char> left1, left2, fix1, fix2;
        for (auto [e0, e1] = g1_range(d, c); e0 < e1; ++e0) {
            raw1.push_back(g1_gemm(b, e0));
            left1.push_back(b.g1_left[static_cast<std::size_t>(e0)] != 0);
            fix1.push_back(0);
        }
        for (auto [e0, e1] = g2_range(d, c); e0 < e1; ++e0) {
            raw2.push_back(g2_gemm(b, e0));
            left2.push_back(b.g2_left[static_cast<std::size_t>(e0)] != 0);
            fix2.push_back(d.g2[static_cast<std::size_t>(e0)].b_psi ? 1 : 0);
        }
        ss.in1 += static_cast<long>(raw1.size());
        ss.in2 += static_cast<long>(raw2.size());
        std::vector<Gemm> s1 = st1 ? stack_stage(b, raw1, left1, fix1, kU, true, ss) : raw1;
        std::vector<Gemm> s2 = st2 ? stack_stage(b, raw2, left2, fix2, kV, false, ss) : raw2;
        ss.out1 += static_cast<long>(s1.size());
        ss.out2 += static_cast<long>(s2.size());
        p.push_back(schedule(std::move(s1), lanes, {kU, 0}, d.chunks[c].u_used));
        p.push_back(schedule(std::move(s2), lanes, {kV, 0}, d.chunks[c].v_used));
    }
    return p;
}

// The sector bands of the Ψ blocks. Two blocks share their L (R) block sector when one stored
// operand block, in one effective transpose, meets both on that side; a union-find over the
// operands of both stages gives the sectors. The blocks of one (L sector, R sector) pair are the
// band's channels. ent1 / ent2: per stage-1 / stage-2 entry its Ψ block (at stage 2 the producer's
// of the U slot it reads), −1 when unknown; prod2: per stage-2 entry the producer's operand and
// transpose (−1 when it reads Ψ).
struct Bands {
    std::vector<int> ent1, ent2, cl, cr;
    std::vector<std::pair<int, int>> prod2;
    std::map<std::pair<int, int>, int> chans;
    long nl = 0, nr = 0;
};

struct Dsu {
    std::vector<int> p;
    explicit Dsu(int n) : p(static_cast<std::size_t>(n)) { std::iota(p.begin(), p.end(), 0); }
    int find(int x) {
        while (p[static_cast<std::size_t>(x)] != x)
            x = p[static_cast<std::size_t>(x)] = p[static_cast<std::size_t>(p[static_cast<std::size_t>(x)])];
        return x;
    }
    void unite(int a, int b) {
        a = find(a);
        b = find(b);
        if (a != b)
            p[static_cast<std::size_t>(std::max(a, b))] = std::min(a, b);
    }
};

Bands find_bands(const Bond& b) {
    const GemmDump& d = b.d;
    Bands out;
    std::unordered_map<long, int> at;
    for (std::size_t i = 0; i < d.psi.size(); ++i)
        at.emplace(d.psi[i].off, static_cast<int>(i));
    const int np = static_cast<int>(d.psi.size());
    out.ent1.assign(d.g1.size(), -1);
    out.ent2.assign(d.g2.size(), -1);
    out.prod2.assign(d.g2.size(), {-1, 0});
    for (std::size_t c = 0; c < d.chunks.size(); ++c) {
        std::unordered_map<long, int> prod; // U offset → stage-1 entry
        for (auto [e0, e1] = g1_range(d, c); e0 < e1; ++e0) {
            const std::size_t e = static_cast<std::size_t>(e0);
            auto it = at.find(d.g1[e].a_off);
            if (it != at.end())
                out.ent1[e] = it->second;
            prod.emplace(d.g1[e].u_off, e0);
        }
        for (auto [e0, e1] = g2_range(d, c); e0 < e1; ++e0) {
            const std::size_t e = static_cast<std::size_t>(e0);
            const GemmDump::G2& x = d.g2[e];
            if (x.b_psi != 0) { // Ψ, or a pre-sum slot (its Ψ block unknown)
                auto it = at.find(x.b_off);
                if (x.b_psi == 1 && it != at.end())
                    out.ent2[e] = it->second;
                continue;
            }
            auto it = prod.find(x.b_off);
            if (it != prod.end()) {
                const std::size_t p1 = static_cast<std::size_t>(it->second);
                out.ent2[e] = out.ent1[p1];
                out.prod2[e] = {d.g1[p1].b_op, b.g1_tb[p1]};
            }
        }
    }
    Dsu L(std::max(np, 1)), R(std::max(np, 1));
    std::map<std::pair<int, int>, int> firstL, firstR; // (operand, transpose) → a Ψ block it meets
    const auto meet = [](Dsu& s, std::map<std::pair<int, int>, int>& first, int op, int t, int pb) {
        if (pb < 0)
            return;
        auto [it, fresh] = first.try_emplace({op, t}, pb);
        if (!fresh)
            s.unite(it->second, pb);
    };
    for (std::size_t e = 0; e < d.g1.size(); ++e)
        meet(b.g1_left[e] ? L : R, b.g1_left[e] ? firstL : firstR, d.g1[e].b_op, b.g1_tb[e], out.ent1[e]);
    for (std::size_t e = 0; e < d.g2.size(); ++e)
        meet(b.g2_left[e] ? L : R, b.g2_left[e] ? firstL : firstR, d.g2[e].a_op, b.g2_ta[e], out.ent2[e]);
    out.cl.resize(static_cast<std::size_t>(np));
    out.cr.resize(static_cast<std::size_t>(np));
    std::set<int> sl, sr;
    for (int i = 0; i < np; ++i) {
        out.cl[static_cast<std::size_t>(i)] = L.find(i);
        out.cr[static_cast<std::size_t>(i)] = R.find(i);
        sl.insert(L.find(i));
        sr.insert(R.find(i));
        ++out.chans[{L.find(i), R.find(i)}];
    }
    out.nl = static_cast<long>(sl.size());
    out.nr = static_cast<long>(sr.size());
    return out;
}

struct BandStats {
    long in1 = 0, out1 = 0, in2 = 0, out2 = 0;
    // The entries' FLOPs and the band GEMMs' (with idle channels).
    double flops_in = 0, flops_out = 0;
    long scr = 0;
};

// The stacking a channel-interleaved layout realizes: per (L sector, R sector) band the Ψ blocks
// of its channels interleaved row by row ([x][channel][y]), the bands ordered by R sector. The stage
// that applies the R block stacks the rows of every band of its R sector that the unit reaches (all
// their channels); the stage that applies the L block stacks the channels of one band side by side.
// A band GEMM computes every channel of the band, used or not.
rp::Program band_program(const Bond& b, const Bands& bd, int lanes, BandStats& bs) {
    const GemmDump& d = b.d;
    const auto P = [&](int pb) {
        return bd.chans.at({bd.cl[static_cast<std::size_t>(pb)], bd.cr[static_cast<std::size_t>(pb)]});
    };
    const auto Pof = [&](int l, int r) { return bd.chans.at({l, r}); };
    rp::Program p;
    for (std::size_t c = 0; c < d.chunks.size(); ++c) {
        for (int stage = 0; stage < 2; ++stage) {
            std::vector<Gemm> raw, out;
            std::vector<int> ent;
            std::vector<char> left;
            std::vector<std::array<int, 3>> extra; // stage 2: producer operand, transpose; R sector of Ψ
            if (stage == 0)
                for (auto [e0, e1] = g1_range(d, c); e0 < e1; ++e0) {
                    raw.push_back(g1_gemm(b, e0));
                    ent.push_back(bd.ent1[static_cast<std::size_t>(e0)]);
                    left.push_back(b.g1_left[static_cast<std::size_t>(e0)] != 0);
                    extra.push_back({d.g1[static_cast<std::size_t>(e0)].unit, 0, 0});
                }
            else
                for (auto [e0, e1] = g2_range(d, c); e0 < e1; ++e0) {
                    const std::size_t e = static_cast<std::size_t>(e0);
                    raw.push_back(g2_gemm(b, e0));
                    ent.push_back(bd.ent2[e]);
                    left.push_back(b.g2_left[e] != 0);
                    extra.push_back({d.g2[e].unit, bd.prod2[e].first, bd.prod2[e].second});
                }
            (stage ? bs.in2 : bs.in1) += static_cast<long>(raw.size());
            // key → (template entry, member set): rows/cols of the band GEMM from the member bands
            using Key = std::vector<long>;
            std::map<Key, std::pair<int, std::set<std::array<long, 3>>>> grp;
            std::vector<Key> order;
            for (std::size_t i = 0; i < raw.size(); ++i) {
                const Gemm& g = raw[i];
                bs.flops_in += g.flops();
                if (ent[i] < 0) {
                    out.push_back(g);
                    bs.flops_out += g.flops();
                    continue;
                }
                const int pb = ent[i];
                const long l = bd.cl[static_cast<std::size_t>(pb)], r = bd.cr[static_cast<std::size_t>(pb)];
                // the stage applies the R block: stage 1 of a chain in the first order, stage 2 in the other
                const bool r_side = !left[i];
                Key key;
                std::array<long, 3> member;
                if (r_side) {
                    // the operand is the right factor; rows stacked over the bands of its R sector
                    key = {0,
                           extra[i][0],
                           g.color,
                           g.b.buf,
                           g.b.off,
                           g.tb,
                           g.n,
                           g.k,
                           g.ldb,
                           static_cast<long>(g.alpha * 1e6)};
                    // other order: distinct (producer L operand, band); first order: distinct band
                    member = {stage ? static_cast<long>(extra[i][1]) * 4 + extra[i][2] : -1, l, g.m};
                }
                else {
                    // the operand is the left factor; one band, its channels side by side
                    key = {1,
                           extra[i][0],
                           g.color,
                           g.a.buf,
                           g.a.off,
                           g.ta,
                           g.m,
                           g.k,
                           g.lda,
                           static_cast<long>(g.alpha * 1e6),
                           r,
                           stage ? static_cast<long>(extra[i][1]) * 4 + extra[i][2] : -1};
                    member = {l, r, 0};
                }
                auto [it, fresh] =
                    grp.try_emplace(key, std::pair<int, std::set<std::array<long, 3>>>{static_cast<int>(i), {}});
                if (fresh)
                    order.push_back(key);
                it->second.second.insert(member);
            }
            std::map<int, long> cur;
            for (const Key& key : order) {
                const auto& [ti, mem] = grp[key];
                Gemm g = raw[static_cast<std::size_t>(ti)];
                const int pb = ent[static_cast<std::size_t>(ti)];
                long& at = cur[g.color];
                const int cbuf = stage ? kV : kU;
                if (key[0] == 0) {
                    long M = 0;
                    const long r = bd.cr[static_cast<std::size_t>(pb)];
                    // a member's rows (the band's L sector, or at stage 2 of the other order the L
                    // block's output sector) times the band's channels
                    for (const std::array<long, 3>& m : mem)
                        M += m[2] * Pof(static_cast<int>(m[1]), static_cast<int>(r));
                    g.m = static_cast<int>(M);
                    g.lda = g.k;
                    g.a = place(g.a.buf, g.a.off, M * g.k, b.buf_len[static_cast<std::size_t>(g.a.buf)], bs.scr);
                    g.c = place(cbuf, at, M * g.n, b.buf_len[static_cast<std::size_t>(cbuf)], bs.scr);
                    g.ldc = g.n;
                    at += M * g.n;
                }
                else {
                    const long N = static_cast<long>(g.n) * P(pb);
                    g.n = static_cast<int>(N);
                    g.ldb = static_cast<int>(N);
                    g.ldc = static_cast<int>(N);
                    g.b = place(g.b.buf, g.b.off, N * g.k, b.buf_len[static_cast<std::size_t>(g.b.buf)], bs.scr);
                    g.c = place(cbuf, at, N * g.m, b.buf_len[static_cast<std::size_t>(cbuf)], bs.scr);
                    at += N * g.m;
                }
                bs.flops_out += g.flops();
                out.push_back(g);
            }
            (stage ? bs.out2 : bs.out1) += static_cast<long>(out.size());
            p.push_back(
                schedule(std::move(out), lanes, {stage ? kV : kU, 0}, stage ? d.chunks[c].v_used : d.chunks[c].u_used));
        }
    }
    return p;
}

// GEMMs whose result no reduction reads: stage-2 entries into a V slot without a reduction, and
// stage-1 entries into a U slot that only such entries (or nothing) read.
struct Dead {
    long g1 = 0, g2 = 0;
    double f1 = 0, f2 = 0;
    // Per entry (dump order): dead.
    std::vector<char> d1, d2;
};

// The pre-sums of the dump as the executor launches them: each slot run goes to the chunk whose stage 2 reads its
// slot (the runs come chunk by chunk), and up to four runs of one chunk side by side with the same sources form one
// group (the executor's rule). read / written: the elements the gather reads and writes per apply.
rp::Gather gather_of(const Bond& b, double& read, double& written) {
    const GemmDump& d = b.d;
    rp::Gather g;
    g.psi_buf = kPsi;
    g.u_buf = kU;
    g.v_buf = kV;
    for (const GemmDump::Red& x : d.pre) {
        g.voff.push_back(x.from_u == 2 ? static_cast<int>(x.v_off) : ~static_cast<int>(x.v_off));
        g.zeta.push_back(x.zeta);
    }
    const std::size_t nck = d.chunks.size();
    std::vector<std::unordered_set<long>> reads(nck);
    for (std::size_t c = 0; c < nck; ++c)
        for (auto [e0, e1] = g2_range(d, c); e0 < e1; ++e0)
            if (d.g2[static_cast<std::size_t>(e0)].b_psi == 2)
                reads[c].insert(d.g2[static_cast<std::size_t>(e0)].b_off);
    g.chunk_lo.assign(nck + 1, 0);
    std::size_t c = 0;
    std::size_t start = 0; // the first group of chunk c
    read = written = 0;
    for (const GemmDump::RedRun& r : d.prerun) {
        if (nck > 0 && !reads[c].count(r.s_off))
            for (std::size_t c2 = c + 1; c2 < nck; ++c2)
                if (reads[c2].count(r.s_off)) {
                    for (std::size_t x = c + 1; x <= c2; ++x)
                        g.chunk_lo[x] = static_cast<int>(g.soff.size());
                    c = c2;
                    start = g.soff.size();
                    break;
                }
        const int n = r.hi - r.lo;
        const std::size_t ng = g.soff.size();
        written += r.len;
        if (ng > start) {
            const std::size_t k = ng - 1;
            int& nt = g.nt[k];
            if (nt < 4 && r.len == g.len[k] && n == g.ehi[k] - g.elo[k]
                && r.s_off == g.soff[k] + static_cast<long>(nt) * g.len[k] && r.lo == g.elo[k] + nt * n
                && std::equal(g.voff.begin() + r.lo, g.voff.begin() + r.hi, g.voff.begin() + g.elo[k])) {
                ++nt;
                continue;
            }
        }
        g.soff.push_back(static_cast<int>(r.s_off));
        g.len.push_back(r.len);
        g.elo.push_back(r.lo);
        g.ehi.push_back(r.hi);
        g.nt.push_back(1);
        read += static_cast<double>(r.len) * n;
    }
    for (std::size_t x = c + 1; x <= nck; ++x)
        g.chunk_lo[x] = static_cast<int>(g.soff.size());
    return g;
}

Dead dead_gemms(const Bond& b) {
    const GemmDump& d = b.d;
    Dead out;
    out.d1.assign(d.g1.size(), 0);
    out.d2.assign(d.g2.size(), 0);
    // the U slots the pre-sums read (the dump has no chunk ranges of the pre-sums: a slot read in
    // any chunk counts as read in every chunk, so the count of unread GEMMs is a lower bound)
    std::unordered_set<long> pre_u;
    for (const GemmDump::Red& x : d.pre)
        if (x.from_u == 1)
            pre_u.insert(x.v_off);
    for (std::size_t c = 0; c < d.chunks.size(); ++c) {
        std::unordered_set<long> red_v, red_u, live_u;
        for (int r = d.chunks[c].red_lo; r < d.chunks[c].red_hi; ++r) {
            const GemmDump::RedRun& rr = d.redrun[static_cast<std::size_t>(r)];
            for (int e = rr.lo; e < rr.hi; ++e)
                (d.red[static_cast<std::size_t>(e)].from_u ? red_u : red_v)
                    .insert(d.red[static_cast<std::size_t>(e)].v_off);
        }
        live_u = red_u;
        live_u.insert(pre_u.begin(), pre_u.end());
        for (auto [e0, e1] = g2_range(d, c); e0 < e1; ++e0) {
            const GemmDump::G2& x = d.g2[static_cast<std::size_t>(e0)];
            if (!red_v.count(x.v_off)) {
                out.d2[static_cast<std::size_t>(e0)] = 1;
                ++out.g2;
                out.f2 += 2.0 * x.rows * x.cols * x.k;
            }
            else if (x.b_psi == 0)
                live_u.insert(x.b_off);
        }
        for (auto [e0, e1] = g1_range(d, c); e0 < e1; ++e0) {
            const GemmDump::G1& x = d.g1[static_cast<std::size_t>(e0)];
            if (!live_u.count(x.u_off)) {
                out.d1[static_cast<std::size_t>(e0)] = 1;
                ++out.g1;
                out.f1 += 2.0 * x.rows * x.cols * x.k;
            }
        }
    }
    return out;
}

// The other contraction order of a chain Ψ → U = Ψ·op(O^R) → V = op(O^L)·U: U' = op(O^L)·Ψ first,
// then V = U'·op(O^R). A U slot qualifies when one colour-0 stage-1 entry writes it and stage-2
// entries read it; each reader then gets its own U' (written past the chunk's U extent). policy:
// 0 = every qualifying chain, 1 = where it saves FLOPs.
struct OrderStats {
    long chains = 0, swapped = 0;
    double f_before = 0, f_after = 0;
    // The most U' doubles one chunk adds.
    long u_extra = 0;
};

rp::Program order_program(const Bond& b, int policy, int lanes, OrderStats& os, const Dead* dead = nullptr) {
    const GemmDump& d = b.d;
    rp::Program p;
    for (std::size_t c = 0; c < d.chunks.size(); ++c) {
        const auto [a0, a1] = g1_range(d, c);
        const auto [b0, b1] = g2_range(d, c);
        std::unordered_map<long, std::vector<int>> prod, cons;
        for (int e = a0; e < a1; ++e)
            if (!dead || !dead->d1[static_cast<std::size_t>(e)])
                prod[d.g1[static_cast<std::size_t>(e)].u_off].push_back(e);
        for (int e = b0; e < b1; ++e)
            if (d.g2[static_cast<std::size_t>(e)].b_psi == 0)
                cons[d.g2[static_cast<std::size_t>(e)].b_off].push_back(e);
        std::vector<char> drop1(static_cast<std::size_t>(a1 - a0), 0), drop2(static_cast<std::size_t>(b1 - b0), 0);
        std::vector<Gemm> s1, s2;
        long ucur = d.chunks[c].u_used;
        for (const auto& [slot, pe] : prod) {
            if (pe.size() != 1)
                continue;
            const auto it = cons.find(slot);
            if (it == cons.end())
                continue;
            const Gemm g1 = g1_gemm(b, pe[0]);
            if (g1.color != 0)
                continue;
            bool ok = true;
            double f0 = g1.flops(), f1 = 0;
            for (int e : it->second) {
                const Gemm g2 = g2_gemm(b, e);
                ok = ok && g2.k == g1.m && g2.n == g1.n;
                f0 += g2.flops();
                f1 += 2.0 * g2.m * g1.k * g2.k + 2.0 * g2.m * g1.n * g1.k;
            }
            if (!ok)
                continue;
            ++os.chains;
            os.f_before += f0;
            const bool swap = policy == 0 || f1 < f0;
            if (!swap) {
                os.f_after += f0;
                continue;
            }
            ++os.swapped;
            os.f_after += f1;
            drop1[static_cast<std::size_t>(pe[0] - a0)] = 1;
            for (int e : it->second) {
                drop2[static_cast<std::size_t>(e - b0)] = 1;
                const Gemm g2 = g2_gemm(b, e);
                Gemm x; // U' = op(O^L) · Ψ
                x.color = 0;
                x.ta = g2.ta;
                x.tb = 0;
                x.m = g2.m;
                x.n = g1.k;
                x.k = g2.k;
                x.lda = g2.lda;
                x.ldb = g1.lda;
                x.ldc = g1.k;
                x.a = g2.a;
                x.b = g1.a;
                x.c = {kU, ucur};
                Gemm y; // V += sgn · U' · op(O^R)
                y.color = g2.color;
                y.ta = 0;
                y.tb = g1.tb;
                y.m = g2.m;
                y.n = g1.n;
                y.k = g1.k;
                y.lda = g1.k;
                y.ldb = g1.ldb;
                y.ldc = g2.ldc;
                y.alpha = g1.alpha * g2.alpha;
                y.a = x.c;
                y.b = g1.b;
                y.c = g2.c;
                ucur += static_cast<long>(x.m) * x.n;
                s1.push_back(x);
                s2.push_back(y);
            }
        }
        for (int e = a0; e < a1; ++e)
            if (!drop1[static_cast<std::size_t>(e - a0)] && (!dead || !dead->d1[static_cast<std::size_t>(e)]))
                s1.push_back(g1_gemm(b, e));
        for (int e = b0; e < b1; ++e)
            if (!drop2[static_cast<std::size_t>(e - b0)] && (!dead || !dead->d2[static_cast<std::size_t>(e)]))
                s2.push_back(g2_gemm(b, e));
        os.u_extra = std::max(os.u_extra, ucur - d.chunks[c].u_used);
        p.push_back(schedule(std::move(s1), lanes, {kU, 0}, ucur));
        p.push_back(schedule(std::move(s2), lanes, {kV, 0}, d.chunks[c].v_used));
    }
    return p;
}

// ---- cuTENSOR block-sparse contractions -------------------------------------------------------

// The Ψ/σ layout by offset, and the sector pair (row, column) of every U and V slot of a chunk
// from the Ψ blocks the stage-1 entries read and the σ blocks the reductions write (−1 where the
// dump does not name it).
struct SlotSectors {
    // Ψ/σ offset → layout block.
    std::unordered_map<long, int> psi_at;
    std::unordered_map<long, std::pair<int, int>> u, v;
};

SlotSectors slot_sectors(const GemmDump& d, std::size_t c) {
    SlotSectors ss;
    for (std::size_t i = 0; i < d.psi.size(); ++i)
        ss.psi_at.emplace(d.psi[i].off, static_cast<int>(i));
    const auto blk = [&](long off) -> const GemmDump::Blk* {
        const auto it = ss.psi_at.find(off);
        return it == ss.psi_at.end() ? nullptr : &d.psi[static_cast<std::size_t>(it->second)];
    };
    std::unordered_map<long, long> v_to_s, u_to_s;
    for (int r = d.chunks[c].red_lo; r < d.chunks[c].red_hi; ++r) {
        const GemmDump::RedRun& rr = d.redrun[static_cast<std::size_t>(r)];
        for (int e = rr.lo; e < rr.hi; ++e) {
            const GemmDump::Red& x = d.red[static_cast<std::size_t>(e)];
            (x.from_u ? u_to_s : v_to_s).emplace(x.v_off, x.s_off);
        }
    }
    const auto [a0, a1] = g1_range(d, c);
    for (int e = a0; e < a1; ++e) {
        const GemmDump::G1& x = d.g1[static_cast<std::size_t>(e)];
        const GemmDump::Blk* p = blk(x.a_off);
        ss.u.emplace(x.u_off, std::make_pair(p ? p->li : -1, -1));
    }
    const auto [b0, b1] = g2_range(d, c);
    for (int e = b0; e < b1; ++e) {
        const GemmDump::G2& x = d.g2[static_cast<std::size_t>(e)];
        const auto vs = v_to_s.find(x.v_off);
        const GemmDump::Blk* s = vs == v_to_s.end() ? nullptr : blk(vs->second);
        ss.v.emplace(x.v_off, std::make_pair(s ? s->li : -1, s ? s->rj : -1));
        if (x.b_psi == 0 && s) {
            auto it = ss.u.find(x.b_off);
            if (it != ss.u.end() && it->second.second < 0)
                it->second.second = s->rj;
        }
    }
    for (auto& [off, lr] : ss.u)
        if (lr.second < 0) {
            const auto us = u_to_s.find(off);
            if (us != u_to_s.end())
                if (const GemmDump::Blk* s = blk(us->second))
                    lr.second = s->rj;
        }
    return ss;
}

// How the GEMMs of a contraction become block-sparse tensors. Batch: the modes are the bond's
// sectors plus a term mode t (in A, B and C). Fold: every section is a (term, sector) pair, so
// the terms are diagonal blocks of one contraction. Diag: every GEMM has its own sections (a grouped
// GEMM in cuTENSOR's terms; split by colour so no two blocks of C coincide).
enum class CtForm { Batch, Fold, Diag };

enum Mode : std::int32_t { kT = 0, kL = 1, kR = 2, kP = 3, kQ = 4 };

// The sections of one mode of one contraction: section key → index, with extents.
struct ModeSections {
    std::unordered_map<std::int64_t, int> at;
    std::vector<std::int64_t> ext;
    long conflict = 0;
    int get(std::int64_t key, std::int64_t extent) {
        const auto [it, fresh] = at.try_emplace(key, static_cast<int>(ext.size()));
        if (fresh)
            ext.push_back(extent);
        else if (ext[static_cast<std::size_t>(it->second)] != extent) {
            ++conflict; // the same key with another extent: a section of its own
            ext.push_back(extent);
            return static_cast<int>(ext.size()) - 1;
        }
        return it->second;
    }
};

// A block-sparse tensor under construction: blocks deduplicated by coordinates.
struct TensorBuilder {
    std::vector<std::int32_t> modes;
    std::map<std::vector<std::int32_t>, int> at;
    rp::BsTensor t;
    long dup = 0;
    void add(const std::vector<std::int32_t>& coord, const std::vector<std::int64_t>& stride, rp::Ref ref) {
        if (const auto it = at.find(coord); it != at.end()) {
            const rp::Ref& r = t.block[static_cast<std::size_t>(it->second)];
            dup += r.buf != ref.buf || r.off != ref.off;
            return;
        }
        at.emplace(coord, static_cast<int>(t.block.size()));
        t.coord.insert(t.coord.end(), coord.begin(), coord.end());
        t.stride.insert(t.stride.end(), stride.begin(), stride.end());
        t.block.push_back(ref);
    }
    void finish(std::map<std::int32_t, ModeSections>& sec) {
        for (std::int32_t m : modes) {
            const ModeSections& s = sec[m];
            t.sections.push_back(static_cast<std::uint32_t>(s.ext.size()));
            t.extent.insert(t.extent.end(), s.ext.begin(), s.ext.end());
        }
        // cuTENSOR takes the stride order of the first block as the reference: put a block whose
        // strides are all distinct first.
        const std::size_t n = t.block.size(), m = modes.size();
        for (std::size_t b = 0; b < n; ++b) {
            std::vector<std::int64_t> st(t.stride.begin() + static_cast<long>(b * m),
                                         t.stride.begin() + static_cast<long>((b + 1) * m));
            std::sort(st.begin(), st.end());
            if (std::adjacent_find(st.begin(), st.end()) != st.end())
                continue;
            if (b) {
                for (std::size_t i = 0; i < m; ++i) {
                    std::swap(t.coord[i], t.coord[b * m + i]);
                    std::swap(t.stride[i], t.stride[b * m + i]);
                }
                std::swap(t.block[0], t.block[b]);
            }
            break;
        }
    }
};

struct CtStats {
    long contractions = 0, entries = 0, unknown = 0, conflict = 0, dup = 0;
};

std::int64_t key2(std::int64_t t, std::int64_t x) {
    return (t << 32) ^ (x & 0xffffffffLL);
}

// The contractions of the given entries of one stage: one per (transpose, sign) class, per unit
// too when per_term, per colour too in the Diag form.
std::vector<rp::BsContraction> ct_stage(const Bond& b,
                                        const SlotSectors& ss,
                                        int stage,
                                        const std::vector<int>& entries,
                                        CtForm form,
                                        bool per_term,
                                        CtStats& cs) {
    const GemmDump& d = b.d;
    const auto unit_of = [&](int e) {
        return stage ? d.g2[static_cast<std::size_t>(e)].unit : d.g1[static_cast<std::size_t>(e)].unit;
    };
    std::map<std::tuple<int, double, int, int>, std::vector<int>> cls; // (trans, alpha, unit, colour)
    for (int e : entries) {
        const int tr = stage ? b.g2_ta[static_cast<std::size_t>(e)] : b.g1_tb[static_cast<std::size_t>(e)];
        const double al = stage ? b.g2_alpha[static_cast<std::size_t>(e)] : b.g1_alpha[static_cast<std::size_t>(e)];
        const int col = stage ? d.g2[static_cast<std::size_t>(e)].color : d.g1[static_cast<std::size_t>(e)].color;
        cls[{tr, al, per_term ? unit_of(e) : -1, form == CtForm::Diag ? col : -1}].push_back(e);
    }
    const bool batch = form == CtForm::Batch;
    std::vector<rp::BsContraction> out;
    for (const auto& [key, list] : cls) {
        const int tr = std::get<0>(key);
        std::map<std::int32_t, ModeSections> sec;
        std::map<int, int> tix; // unit → term index
        rp::BsContraction k;
        k.alpha = std::get<1>(key);
        const auto withT = [&](std::vector<std::int32_t> m) {
            if (batch)
                m.insert(m.begin(), kT);
            return m;
        };
        if (stage == 0) {
            k.mode_a = withT({kL, kR});
            k.mode_b = withT(tr ? std::vector<std::int32_t>{kP, kR} : std::vector<std::int32_t>{kR, kP});
            k.mode_c = withT({kL, kP});
        }
        else {
            k.mode_a = withT(tr ? std::vector<std::int32_t>{kL, kQ} : std::vector<std::int32_t>{kQ, kL});
            k.mode_b = withT({kL, kP});
            k.mode_c = withT({kQ, kP});
        }
        TensorBuilder A{k.mode_a, {}, {}, 0}, B{k.mode_b, {}, {}, 0}, C{k.mode_c, {}, {}, 0};
        for (int e : list) {
            const Gemm g = stage ? g2_gemm(b, e) : g1_gemm(b, e);
            const int t = tix.try_emplace(unit_of(e), static_cast<int>(tix.size())).first->second;
            ++cs.entries;
            // the sector of each index of this GEMM (−1 unknown)
            int li = -1, rj = -1, rp_ = -1, lq = -1;
            if (stage == 0) {
                if (const auto it = ss.psi_at.find(g.a.off); it != ss.psi_at.end()) {
                    li = d.psi[static_cast<std::size_t>(it->second)].li;
                    rj = d.psi[static_cast<std::size_t>(it->second)].rj;
                }
                if (const auto it = ss.u.find(g.c.off); it != ss.u.end())
                    rp_ = it->second.second;
            }
            else {
                const GemmDump::G2& x = d.g2[static_cast<std::size_t>(e)];
                if (x.b_psi == 1) {
                    if (const auto it = ss.psi_at.find(x.b_off); it != ss.psi_at.end()) {
                        li = d.psi[static_cast<std::size_t>(it->second)].li;
                        rp_ = d.psi[static_cast<std::size_t>(it->second)].rj;
                    }
                }
                else if (const auto it = ss.u.find(x.b_off); x.b_psi == 0 && it != ss.u.end()) {
                    li = it->second.first;
                    rp_ = it->second.second;
                }
                if (const auto it = ss.v.find(x.v_off); it != ss.v.end()) {
                    lq = it->second.first;
                    if (rp_ < 0)
                        rp_ = it->second.second;
                }
            }
            // the section key of an index: its sector, per term in the Fold form, per GEMM in the
            // Diag form; an unknown sector gets a key of its own
            const auto sk = [&](int sector, int salt) -> std::int64_t {
                if (form == CtForm::Diag)
                    return key2(e, salt);
                if (sector < 0) {
                    ++cs.unknown;
                    return key2(std::int64_t{1} << 30 | e, salt);
                }
                return form == CtForm::Fold ? key2(t + 1, sector) : sector;
            };
            const auto co = [&](std::initializer_list<int> xs) {
                std::vector<std::int32_t> v;
                if (batch)
                    v.push_back(sec[kT].get(t, 1));
                for (int x : xs)
                    v.push_back(x);
                return v;
            };
            // the term mode has extent 1: its stride only has to sort above the others
            const auto sd = [&](std::int64_t ld, std::int64_t rows) {
                const std::int64_t ts = rows * ld > ld ? rows * ld : ld + 1;
                return batch ? std::vector<std::int64_t>{ts, ld, 1} : std::vector<std::int64_t>{ld, 1};
            };
            if (stage == 0) {
                const int sl = sec[kL].get(sk(li, 1), g.m), sr = sec[kR].get(sk(rj, 2), g.k),
                          sp = sec[kP].get(sk(rp_, 3), g.n);
                A.add(co({sl, sr}), sd(g.lda, g.m), g.a);
                B.add(tr ? co({sp, sr}) : co({sr, sp}), sd(g.ldb, tr ? g.n : g.k), g.b);
                C.add(co({sl, sp}), sd(g.ldc, g.m), g.c);
            }
            else {
                const int sl = sec[kL].get(sk(li, 1), g.k), sq = sec[kQ].get(sk(lq, 4), g.m),
                          sp = sec[kP].get(sk(rp_, 3), g.n);
                A.add(tr ? co({sl, sq}) : co({sq, sl}), sd(g.lda, tr ? g.k : g.m), g.a);
                B.add(co({sl, sp}), sd(g.ldb, g.k), g.b);
                C.add(co({sq, sp}), sd(g.ldc, g.m), g.c);
            }
        }
        for (auto& [m, s] : sec)
            cs.conflict += s.conflict;
        cs.dup += A.dup + B.dup + C.dup;
        A.finish(sec);
        B.finish(sec);
        C.finish(sec);
        k.a = std::move(A.t);
        k.b = std::move(B.t);
        k.c = std::move(C.t);
        out.push_back(std::move(k));
        ++cs.contractions;
    }
    return out;
}

// The whole bond as cuTENSOR steps (one stage-1 and one stage-2 step per chunk).
std::vector<rp::BsStep> ct_program(const Bond& b, CtForm form, CtStats& cs) {
    const GemmDump& d = b.d;
    std::vector<rp::BsStep> steps;
    for (std::size_t c = 0; c < d.chunks.size(); ++c) {
        const SlotSectors ss = slot_sectors(d, c);
        for (int stage = 0; stage < 2; ++stage) {
            std::vector<int> ent;
            for (auto [e0, e1] = stage ? g2_range(d, c) : g1_range(d, c); e0 < e1; ++e0)
                ent.push_back(e0);
            rp::BsStep s;
            s.zero = {stage ? kV : kU, 0};
            s.zero_len = stage ? d.chunks[c].v_used : d.chunks[c].u_used;
            s.list = ct_stage(b, ss, stage, ent, form, false, cs);
            steps.push_back(std::move(s));
        }
    }
    return steps;
}

// The first `units` term units of chunk 0, one contraction per unit and class, and the same
// entries as the executor would batch them.
void term_programs(const Bond& b, int units, std::vector<rp::BsStep>& ct, rp::Program& gemm, CtStats& cs, double& fl) {
    const GemmDump& d = b.d;
    const SlotSectors ss = slot_sectors(d, 0);
    std::set<int> keep;
    for (auto [e0, e1] = g1_range(d, 0); e0 < e1; ++e0)
        if (d.g1[static_cast<std::size_t>(e0)].unit >= 0 && static_cast<int>(keep.size()) < units)
            keep.insert(d.g1[static_cast<std::size_t>(e0)].unit);
    fl = 0;
    for (int stage = 0; stage < 2; ++stage) {
        std::vector<int> ent;
        std::vector<Gemm> gl;
        for (auto [e0, e1] = stage ? g2_range(d, 0) : g1_range(d, 0); e0 < e1; ++e0) {
            const int u = stage ? d.g2[static_cast<std::size_t>(e0)].unit : d.g1[static_cast<std::size_t>(e0)].unit;
            if (!keep.count(u))
                continue;
            ent.push_back(e0);
            gl.push_back(stage ? g2_gemm(b, e0) : g1_gemm(b, e0));
            fl += gl.back().flops();
        }
        rp::BsStep s;
        s.zero = {stage ? kV : kU, 0};
        s.zero_len = stage ? d.chunks[0].v_used : d.chunks[0].u_used;
        gemm.push_back(schedule(std::move(gl), static_cast<int>(d.head.lanes), s.zero, s.zero_len));
        s.list = ct_stage(b, ss, stage, ent, CtForm::Fold, true, cs);
        ct.push_back(std::move(s));
    }
}

// The executor's batching of the entries some reduction reads.
rp::Program pruned_program(const Bond& b, const Dead& dg, int lanes) {
    const GemmDump& d = b.d;
    rp::Program p;
    for (std::size_t c = 0; c < d.chunks.size(); ++c) {
        std::vector<Gemm> s1, s2;
        for (auto [e0, e1] = g1_range(d, c); e0 < e1; ++e0)
            if (!dg.d1[static_cast<std::size_t>(e0)])
                s1.push_back(g1_gemm(b, e0));
        for (auto [e0, e1] = g2_range(d, c); e0 < e1; ++e0)
            if (!dg.d2[static_cast<std::size_t>(e0)])
                s2.push_back(g2_gemm(b, e0));
        p.push_back(schedule(std::move(s1), lanes, {kU, 0}, d.chunks[c].u_used));
        p.push_back(schedule(std::move(s2), lanes, {kV, 0}, d.chunks[c].v_used));
    }
    return p;
}

// A bound for batching alone: every entry of the bond in one step, one batched call per shape
// (colours, signs and chunks ignored, so the result is not the matvec's).
rp::Program shape_bound_program(const Bond& b, int lanes) {
    const GemmDump& d = b.d;
    std::vector<Gemm> all;
    for (std::size_t c = 0; c < d.chunks.size(); ++c) {
        for (auto [e0, e1] = g1_range(d, c); e0 < e1; ++e0)
            all.push_back(g1_gemm(b, e0));
        for (auto [e0, e1] = g2_range(d, c); e0 < e1; ++e0)
            all.push_back(g2_gemm(b, e0));
    }
    for (Gemm& g : all) {
        g.color = 0;
        g.alpha = 1.0;
    }
    return {schedule(std::move(all), lanes, {kU, 0}, 0)};
}

// Per step and run of base_program: whether the stored operand is the left factor.
std::vector<std::vector<char>> base_sides(const Bond& b) {
    const GemmDump& d = b.d;
    std::vector<std::vector<char>> out;
    for (std::size_t c = 0; c < d.chunks.size(); ++c)
        for (int stage = 0; stage < 2; ++stage) {
            std::vector<char> v;
            const int rlo = stage ? d.chunks[c].g2_lo : d.chunks[c].g1_lo;
            const int rhi = stage ? d.chunks[c].g2_hi : d.chunks[c].g1_hi;
            for (int r = rlo; r < rhi; ++r)
                v.push_back((stage ? d.g2side : d.g1side)[static_cast<std::size_t>(r)] != 0);
            out.push_back(std::move(v));
        }
    return out;
}

// The same program with every run's C blocks laid out one after the other in the scratch buffer
// (each step from offset 0): the layout a compiler that places U/V slots in run order would give.
// Timing only: stage 2 then reads U slots that stage 1 did not write. need = the doubles it uses.
rp::Program relaid_program(const rp::Program& p, long& need) {
    rp::Program q = p;
    for (rp::Step& s : q) {
        long off = 0;
        for (const rp::Run& r : s.runs)
            for (int e = r.lo; e < r.hi; ++e) {
                s.c[static_cast<std::size_t>(e)] = {kScr, off};
                off += static_cast<long>(r.m) * r.n;
            }
        need = std::max(need, off);
    }
    return q;
}

// Twins: within one colour segment of a step, runs that agree in operand side, shape and sign and
// differ in the stored operand's transpose (a term and its transposed partner issue such pairs).
struct TwinGroup {
    // Runs with the stored operand untransposed / transposed.
    std::vector<int> t0, t1;
};
std::vector<std::vector<TwinGroup>> twin_groups(const rp::Program& p, const std::vector<std::vector<char>>& side) {
    std::vector<std::vector<TwinGroup>> out(p.size());
    for (std::size_t s = 0; s < p.size(); ++s) {
        std::map<std::tuple<int, int, int, int, int, double>, TwinGroup> g;
        int seg = 0;
        for (std::size_t r = 0; r < p[s].runs.size(); ++r) {
            const rp::Run& x = p[s].runs[r];
            if (x.join)
                ++seg;
            const bool left = side[s][r] != 0;
            TwinGroup& t = g[{seg, left ? 1 : 0, x.m, x.n, x.k, x.alpha}];
            ((left ? x.ta : x.tb) ? t.t1 : t.t0).push_back(static_cast<int>(r));
        }
        for (auto& [k, t] : g)
            if (!t.t0.empty() && !t.t1.empty())
                out[s].push_back(std::move(t));
    }
    return out;
}

long entries_of(const rp::Run& r) {
    return r.hi - r.lo;
}
int largest(const rp::Step& s, const std::vector<int>& runs) {
    int best = runs.front();
    for (int r : runs)
        if (entries_of(s.runs[static_cast<std::size_t>(r)]) > entries_of(s.runs[static_cast<std::size_t>(best)]))
            best = r;
    return best;
}

// Rebuilds a step from runs in the given order; each run keeps its entries. Lanes round-robin over
// the issued calls (a partner shares its lead's lane), joins where a colour segment starts.
rp::Step rebuild(const rp::Step& s, const std::vector<std::pair<int, int>>& order, int lanes) {
    rp::Step o;
    o.zero = s.zero;
    o.zero_len = s.zero_len;
    int calls = 0;
    for (std::size_t i = 0; i < order.size(); ++i) {
        const auto [r, pair] = order[i];
        rp::Run x = s.runs[static_cast<std::size_t>(r)];
        const bool partner = pair == -2;
        const int n = x.hi - x.lo;
        const int lo = static_cast<int>(o.a.size());
        for (int e = x.lo; e < x.hi; ++e) {
            o.a.push_back(s.a[static_cast<std::size_t>(e)]);
            o.b.push_back(s.b[static_cast<std::size_t>(e)]);
            o.c.push_back(s.c[static_cast<std::size_t>(e)]);
        }
        x.lo = lo;
        x.hi = lo + n;
        if (partner)
            x.lane = o.runs.back().lane;
        else
            x.lane = calls++ % std::max(1, lanes);
        x.pair = pair >= 0 ? static_cast<int>(o.runs.size()) + 1 : pair;
        o.runs.push_back(x);
    }
    return o;
}

// Each twin group's largest untransposed and largest transposed run as one grouped GEMM of two
// groups (Issue::Twins), the other runs as they were.
rp::Program twin_pair_program(const rp::Program& p,
                              const std::vector<std::vector<TwinGroup>>& tg,
                              int lanes,
                              long& pairs) {
    rp::Program q;
    for (std::size_t s = 0; s < p.size(); ++s) {
        std::map<int, int> partner_of; // lead → partner
        std::set<int> partners;
        for (const TwinGroup& t : tg[s]) {
            int a = largest(p[s], t.t0), b = largest(p[s], t.t1);
            if (b < a)
                std::swap(a, b);
            partner_of[a] = b;
            partners.insert(b);
            ++pairs;
        }
        std::vector<std::pair<int, int>> order;
        for (int r = 0; r < static_cast<int>(p[s].runs.size()); ++r) {
            if (partners.count(r))
                continue;
            const auto it = partner_of.find(r);
            order.push_back({r, it == partner_of.end() ? -1 : 0});
            if (it != partner_of.end())
                order.push_back({it->second, -2});
        }
        q.push_back(rebuild(p[s], order, lanes));
    }
    return q;
}

// Each twin group as one batched run: the orientation with more entries keeps its largest run; the
// runs of the other orientation join it and read their stored operand from a copy in the target
// orientation and leading dimension (one copy slot per distinct operand block, in the scratch
// buffer). Other runs as they were. need = the scratch doubles; copy = the doubles copied.
rp::Program twin_merge_program(const rp::Program& p,
                               const std::vector<std::vector<char>>& side,
                               const std::vector<std::vector<TwinGroup>>& tg,
                               int lanes,
                               long& need,
                               double& copy,
                               long& merged) {
    rp::Program q;
    long slot_off = 0;
    std::map<std::tuple<int, long, int, int>, long> slot; // (buf, off, rows, ld) → copy offset
    for (std::size_t s = 0; s < p.size(); ++s) {
        rp::Step src = p[s];
        std::map<int, std::vector<int>> joins; // target run → flipped runs
        std::set<int> flipped;
        for (const TwinGroup& t : tg[s]) {
            long n0 = 0, n1 = 0;
            for (int r : t.t0)
                n0 += entries_of(src.runs[static_cast<std::size_t>(r)]);
            for (int r : t.t1)
                n1 += entries_of(src.runs[static_cast<std::size_t>(r)]);
            const std::vector<int>& keep = n0 >= n1 ? t.t0 : t.t1;
            const std::vector<int>& flip = n0 >= n1 ? t.t1 : t.t0;
            const int tgt = largest(src, keep);
            const rp::Run& tr = src.runs[static_cast<std::size_t>(tgt)];
            const bool left = side[s][static_cast<std::size_t>(tgt)] != 0;
            const int trans = left ? tr.ta : tr.tb;
            const int ld = left ? tr.lda : tr.ldb;
            // the stored operand's rows in the target orientation
            const int rows = left ? (trans ? tr.k : tr.m) : (trans ? tr.n : tr.k);
            for (int r : flip) {
                const rp::Run& fr = src.runs[static_cast<std::size_t>(r)];
                for (int e = fr.lo; e < fr.hi; ++e) {
                    rp::Ref& o = left ? src.a[static_cast<std::size_t>(e)] : src.b[static_cast<std::size_t>(e)];
                    const auto [it, fresh] = slot.try_emplace({o.buf, o.off, rows, ld}, slot_off);
                    if (fresh) {
                        slot_off += static_cast<long>(rows) * ld;
                        copy += static_cast<double>(rows) * (left ? (trans ? tr.m : tr.k) : (trans ? tr.k : tr.n));
                    }
                    o = {kScr, it->second};
                }
                joins[tgt].push_back(r);
                flipped.insert(r);
                ++merged;
            }
        }
        // the target runs absorb their flipped runs' entries; the first kept run of a colour segment
        // joins the lanes
        rp::Step o;
        o.zero = src.zero;
        o.zero_len = src.zero_len;
        int calls = 0, seg = 0, emitted_seg = 0;
        for (int r = 0; r < static_cast<int>(src.runs.size()); ++r) {
            if (src.runs[static_cast<std::size_t>(r)].join)
                ++seg;
            if (flipped.count(r))
                continue;
            rp::Run x = src.runs[static_cast<std::size_t>(r)];
            x.join = seg > emitted_seg;
            emitted_seg = seg;
            std::vector<int> members{r};
            const auto it = joins.find(r);
            if (it != joins.end())
                members.insert(members.end(), it->second.begin(), it->second.end());
            const int lo = static_cast<int>(o.a.size());
            for (int m : members) {
                const rp::Run& mr = src.runs[static_cast<std::size_t>(m)];
                for (int e = mr.lo; e < mr.hi; ++e) {
                    o.a.push_back(src.a[static_cast<std::size_t>(e)]);
                    o.b.push_back(src.b[static_cast<std::size_t>(e)]);
                    o.c.push_back(src.c[static_cast<std::size_t>(e)]);
                }
            }
            x.lo = lo;
            x.hi = static_cast<int>(o.a.size());
            x.lane = calls++ % std::max(1, lanes);
            o.runs.push_back(x);
        }
        q.push_back(std::move(o));
    }
    need = std::max(need, slot_off);
    return q;
}

// ---- report ------------------------------------------------------------------------------------

int bucket(int x) {
    int b = 0;
    while ((2 << b) <= x)
        ++b;
    return b;
}
std::string brange(int b) {
    char s[32];
    std::snprintf(s, sizeof s, "%d-%d", 1 << b, (2 << b) - 1);
    return s;
}

struct ClassAcc {
    long gemms = 0, runs = 0;
    double flops = 0, secs = 0, bytes = 0;
};

void shape_report(const rp::Program& base, const std::vector<std::vector<double>>& tr, const Args& a) {
    // (stage, bm, bn, bk) classes, the marginals and the batch sizes
    std::map<std::tuple<int, int, int, int>, ClassAcc> cls;
    std::map<std::pair<int, int>, ClassAcc> marg[3]; // (stage, bucket) for m, n, k
    std::map<int, ClassAcc> batch;                   // entries per run
    double tf = 0, ts = 0;
    for (std::size_t s = 0; s < base.size(); ++s) {
        const int stage = static_cast<int>(s % 2) + 1;
        for (std::size_t r = 0; r < base[s].runs.size(); ++r) {
            const rp::Run& x = base[s].runs[r];
            const long cnt = x.hi - x.lo;
            const double f = flops(x), sec = tr[s][r];
            const double by = 8.0 * cnt * (double(x.m) * x.k + double(x.k) * x.n + 2.0 * x.m * x.n);
            const auto add = [&](ClassAcc& c) {
                c.gemms += cnt;
                c.runs += 1;
                c.flops += f;
                c.secs += sec;
                c.bytes += by;
            };
            add(cls[{stage, bucket(x.m), bucket(x.n), bucket(x.k)}]);
            add(marg[0][{stage, bucket(x.m)}]);
            add(marg[1][{stage, bucket(x.n)}]);
            add(marg[2][{stage, bucket(x.k)}]);
            add(batch[bucket(static_cast<int>(cnt))]);
            tf += f;
            ts += sec;
        }
    }
    const double ridge = a.peak_tf / a.bw_tbs;
    std::printf("\n== shapes (per-run timing: every batched GEMM alone on one stream; %.3f s, %.2f TF)\n",
                ts,
                ts > 0 ? tf / ts / 1e12 : 0.0);
    std::printf("   roofline: FP64 peak %.1f TF, HBM %.2f TB/s, ridge %.1f FLOP/byte (C read and written)\n",
                a.peak_tf,
                a.bw_tbs,
                ridge);
    std::vector<std::pair<std::tuple<int, int, int, int>, ClassAcc>> v(cls.begin(), cls.end());
    std::sort(v.begin(), v.end(), [](const auto& x, const auto& y) { return x.second.secs > y.second.secs; });
    std::printf("   %-5s %-11s %-11s %-11s %9s %7s %7s %7s %7s %8s %7s\n",
                "stage",
                "M",
                "N",
                "K",
                "gemms",
                "runs",
                "time%",
                "flop%",
                "TF",
                "FLOP/B",
                "roof");
    double cum = 0;
    int shown = 0;
    for (const auto& [k, c] : v) {
        const double inten = c.bytes > 0 ? c.flops / c.bytes : 0;
        std::printf("   %-5d %-11s %-11s %-11s %9ld %7ld %6.1f%% %6.1f%% %7.2f %8.2f %7.1f\n",
                    std::get<0>(k),
                    brange(std::get<1>(k)).c_str(),
                    brange(std::get<2>(k)).c_str(),
                    brange(std::get<3>(k)).c_str(),
                    c.gemms,
                    c.runs,
                    100 * c.secs / ts,
                    100 * c.flops / tf,
                    c.secs > 0 ? c.flops / c.secs / 1e12 : 0.0,
                    inten,
                    std::min(a.peak_tf, inten * a.bw_tbs));
        cum += c.secs;
        if (cum > 0.9 * ts || ++shown >= 40)
            break;
    }
    const char* dn[3] = {"M", "N", "K"};
    for (int dd = 0; dd < 3; ++dd) {
        std::printf("   marginal %s:", dn[dd]);
        for (const auto& [k, c] : marg[dd])
            std::printf(" s%d:%s %.0f%%t/%.0f%%f/%.1fTF",
                        k.first,
                        brange(k.second).c_str(),
                        100 * c.secs / ts,
                        100 * c.flops / tf,
                        c.secs > 0 ? c.flops / c.secs / 1e12 : 0.0);
        std::printf("\n");
    }
    std::printf("   GEMMs per batched call:");
    for (const auto& [k, c] : batch)
        std::printf(" %s: %ld runs %.0f%%t %.1fTF",
                    brange(k).c_str(),
                    c.runs,
                    100 * c.secs / ts,
                    c.secs > 0 ? c.flops / c.secs / 1e12 : 0.0);
    std::printf("\n");
    if (!a.csv.empty()) {
        const std::string fn = a.csv + "_shapes.csv";
        if (std::FILE* f = std::fopen(fn.c_str(), "w")) {
            std::fprintf(f, "stage,m_lo,n_lo,k_lo,gemms,runs,flops,seconds,bytes\n");
            for (const auto& [k, c] : cls)
                std::fprintf(f,
                             "%d,%d,%d,%d,%ld,%ld,%.6e,%.6e,%.6e\n",
                             std::get<0>(k),
                             1 << std::get<1>(k),
                             1 << std::get<2>(k),
                             1 << std::get<3>(k),
                             c.gemms,
                             c.runs,
                             c.flops,
                             c.secs,
                             c.bytes);
            std::fclose(f);
        }
    }
}

struct Row {
    std::string name;
    double secs = 0, flops = 0;
    std::string note;
    bool whole = true; // the whole bond's work (the time compares with the base)
};

double max_rel(const std::vector<double>& x, const std::vector<double>& y) {
    double m = 0, s = 0;
    for (std::size_t i = 0; i < x.size() && i < y.size(); ++i) {
        m = std::max(m, std::fabs(x[i] - y[i]));
        s = std::max(s, std::fabs(x[i]));
    }
    return s > 0 ? m / s : m;
}

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc)
                throw std::runtime_error("missing value after " + s);
            return argv[++i];
        };
        if (s == "--reps")
            a.reps = std::atoi(val().c_str());
        else if (s == "--device")
            a.device = std::atoi(val().c_str());
        else if (s == "--term-units")
            a.term_units = std::atoi(val().c_str());
        else if (s == "--lt-top")
            a.lt_top = std::atoi(val().c_str());
        else if (s == "--check-overlap")
            a.check_overlap = true;
        else if (s == "--csv")
            a.csv = val();
        else if (s == "--peak-tf")
            a.peak_tf = std::atof(val().c_str());
        else if (s == "--bw-tbs")
            a.bw_tbs = std::atof(val().c_str());
        else if (s == "--op-cap-gb")
            a.op_cap_gb = std::atof(val().c_str());
        else if (s == "--only") {
            std::string l = val(), t;
            for (char ch : l + ",") {
                if (ch == ',') {
                    if (!t.empty())
                        a.only.insert(t);
                    t.clear();
                }
                else
                    t += ch;
            }
        }
        else if (!s.empty() && s[0] != '-' && a.file.empty())
            a.file = s;
        else
            throw std::runtime_error("unknown argument " + s);
    }
    if (a.file.empty())
        throw std::runtime_error("usage: compop_gemm_replay <file.gdump> [options]");
    return a;
}

// The batching of the bond: per stage the calls, their entries and the share of the work in twin
// runs (the same shape in both transposes of the stored operand), and how much the lanes overlap
// (the runs' isolated seconds over the per-stage synchronized seconds).
void keys_report(const rp::Program& base,
                 const std::vector<std::vector<TwinGroup>>& tg,
                 const std::vector<std::vector<double>>& tr,
                 rp::Device& dev,
                 const rp::Options& o) {
    rp::Options q = o;
    q.sync_steps = true;
    const rp::Timing ts = dev.run(base, q);
    std::printf("\n== keys (batching per stage; twins = the same shape in both transposes of the stored operand)\n");
    std::printf("   %-5s %7s %9s %10s %9s %9s %7s %7s %7s %7s %9s %9s %8s\n",
                "stage",
                "steps",
                "calls",
                "entries",
                "ent/call",
                "t-wt bat",
                "twinG",
                "twinR%",
                "twinE%",
                "twinT%",
                "iso ms",
                "sync ms",
                "overlap");
    for (int stage = 1; stage <= 2; ++stage) {
        long steps = 0, calls = 0, ent = 0, twin_groups = 0, twin_runs = 0, twin_ent = 0;
        double iso = 0, sync = 0, twin_t = 0, wbatch = 0;
        for (std::size_t s = static_cast<std::size_t>(stage - 1); s < base.size(); s += 2) {
            ++steps;
            std::set<int> in_twin;
            for (const TwinGroup& t : tg[s]) {
                ++twin_groups;
                in_twin.insert(t.t0.begin(), t.t0.end());
                in_twin.insert(t.t1.begin(), t.t1.end());
            }
            for (std::size_t r = 0; r < base[s].runs.size(); ++r) {
                const long n = entries_of(base[s].runs[r]);
                const double sec = s < tr.size() && r < tr[s].size() ? tr[s][r] : 0.0;
                ++calls;
                ent += n;
                iso += sec;
                wbatch += sec * n;
                if (in_twin.count(static_cast<int>(r))) {
                    ++twin_runs;
                    twin_ent += n;
                    twin_t += sec;
                }
            }
            if (s < ts.step_s.size())
                sync += ts.step_s[s];
        }
        std::printf("   %-5d %7ld %9ld %10ld %9.1f %9.1f %7ld %6.1f%% %6.1f%% %6.1f%% %9.3f %9.3f %8.2f\n",
                    stage,
                    steps,
                    calls,
                    ent,
                    calls ? double(ent) / calls : 0.0,
                    iso > 0 ? wbatch / iso : 0.0,
                    twin_groups,
                    calls ? 100.0 * twin_runs / calls : 0.0,
                    ent ? 100.0 * twin_ent / ent : 0.0,
                    iso > 0 ? 100.0 * twin_t / iso : 0.0,
                    iso * 1e3,
                    sync * 1e3,
                    sync > 0 ? iso / sync : 0.0);
    }
}

// Host check of the executor's contract: inside one colour segment of a stage, no two GEMMs write
// overlapping C extents (the lanes run them concurrently). Prints the conflicts per stage.
int overlap_report(const Bond& b) {
    const rp::Program base = base_program(b);
    long conflicts = 0, same_run = 0;
    for (std::size_t s = 0; s < base.size(); ++s) {
        int seg = 0;
        std::map<int, std::vector<std::tuple<long, long, int>>> ext; // segment → (lo, hi, run)
        for (std::size_t r = 0; r < base[s].runs.size(); ++r) {
            const rp::Run& x = base[s].runs[r];
            if (x.join)
                ++seg;
            for (int e = x.lo; e < x.hi; ++e) {
                const rp::Ref& c = base[s].c[static_cast<std::size_t>(e)];
                const long lo = c.off, hi = c.off + static_cast<long>(x.m - 1) * x.ldc + x.n;
                ext[seg].push_back({lo, hi, static_cast<int>(r)});
            }
        }
        for (auto& [g, v] : ext) {
            std::sort(v.begin(), v.end());
            long reach = -1;
            int reach_run = -1;
            for (const auto& [lo, hi, r] : v) {
                if (lo < reach) {
                    if (r == reach_run)
                        ++same_run;
                    else {
                        if (conflicts < 5)
                            std::printf("   overlap: step %zu (stage %zu) segment %d: runs %d and %d at offset %ld\n",
                                        s,
                                        s % 2 + 1,
                                        g,
                                        reach_run,
                                        r,
                                        lo);
                        ++conflicts;
                    }
                }
                if (hi > reach) {
                    reach = hi;
                    reach_run = r;
                }
            }
        }
    }
    std::printf("== overlap check: %ld C overlaps between runs of one colour segment, %ld inside one run\n",
                conflicts,
                same_run);
    return conflicts || same_run ? 2 : 0;
}

int run(int argc, char** argv) {
    Args a = parse(argc, argv);
    Bond b = load(a);
    if (a.check_overlap)
        return overlap_report(b);
    // the reordering and cuTENSOR variants model chains in the first order only
    if (b.other_order) {
        if (a.only.empty())
            a.only = {"base", "sync", "micro", "bound", "lanes", "single", "grouped", "resched", "prune", "stack"};
        for (const char* v : {"order", "cutensor", "term"})
            a.only.erase(v);
        if (a.only.empty())
            a.only = {"base"};
        std::printf("   (chains in the other order: no order, cutensor or term variants)\n");
    }
    const GemmDump& d = b.d;
    const rp::Program base = base_program(b);
    const double fl = flops(base);
    long nrun = 0, nent = 0;
    for (const rp::Step& s : base) {
        nrun += static_cast<long>(s.runs.size());
        nent += static_cast<long>(s.a.size());
    }
    long units = 0;
    for (const GemmDump::G1& x : d.g1)
        units = std::max(units, static_cast<long>(x.unit) + 1);
    std::printf("== %s\n   %s sweep %ld %s bond %ld · rank %ld of %ld · lanes %ld · %s forming\n",
                a.file.c_str(),
                d.head.sym ? "SU(2)" : "U(1)",
                static_cast<long>(d.head.sweep),
                d.head.fwd ? "fwd" : "bwd",
                static_cast<long>(d.head.bond),
                static_cast<long>(d.head.rank),
                static_cast<long>(d.head.nranks),
                static_cast<long>(d.head.lanes),
                d.head.form_resident ? "resident" : "rolling");
    double opb = 0;
    for (const GemmDump::Op& o : d.ops)
        opb += 8.0 * o.size;
    std::printf("   Ψ %.1f MB · U %.1f MB · V %.1f MB · operands %zu (%.2f GB%s) · chunks %zu · units %ld\n",
                d.head.total_psi * 8e-6,
                d.head.total_U * 8e-6,
                d.head.total_V * 8e-6,
                d.ops.size(),
                opb * 1e-9,
                b.op_wrapped ? ", wrapped into the cap" : "",
                d.chunks.size(),
                units);
    std::printf("   GEMMs %zu + %zu in %zu + %zu batched calls · %.3f GFLOP per apply\n",
                d.g1.size(),
                d.g2.size(),
                d.g1run.size(),
                d.g2run.size(),
                fl * 1e-9);
    const Dead dg = dead_gemms(b);
    {
        std::printf("   GEMMs no reduction reads: %ld + %ld (%.2f%% of the work)\n",
                    dg.g1,
                    dg.g2,
                    fl > 0 ? 100.0 * (dg.f1 + dg.f2) / fl : 0.0);
    }
    double meas_g = 0;
    long meas_cols = 0;
    for (const GemmDump::Meas& m : d.meas) {
        meas_g += m.gemm1_s + m.gemm2_s;
        meas_cols += m.cols;
        std::printf("   run: %ld applies (%ld columns) · gemm %.4f + %.4f s · kern %.4f s · applies %.4f s → "
                    "%.4f s gemm per column, %.2f TF\n",
                    static_cast<long>(m.applies),
                    static_cast<long>(m.cols),
                    m.gemm1_s,
                    m.gemm2_s,
                    m.kern_s,
                    m.apply_s,
                    m.cols ? (m.gemm1_s + m.gemm2_s) / m.cols : 0.0,
                    m.gemm1_s + m.gemm2_s > 0 ? fl * m.cols / (m.gemm1_s + m.gemm2_s) / 1e12 : 0.0);
    }

    // buffers for every variant
    StackStats st1, st2, st12;
    OrderStats or0, or1, or2;
    Bands bd;
    BandStats bs;
    rp::Program p_st1, p_st2, p_st12, p_or0, p_or1, p_or2, p_band;
    const int lanes = static_cast<int>(d.head.lanes);
    if (a.want("stack")) {
        p_st1 = stack_program(b, true, false, lanes, st1);
        p_st2 = stack_program(b, false, true, lanes, st2);
        p_st12 = stack_program(b, true, true, lanes, st12);
        bd = find_bands(b);
        p_band = band_program(b, bd, lanes, bs);
        b.buf_len[kScr] = std::max({b.buf_len[kScr], st1.scr, st2.scr, st12.scr, bs.scr});
    }
    if (a.want("order")) {
        p_or0 = order_program(b, 0, lanes, or0);
        p_or1 = order_program(b, 1, lanes, or1);
        p_or2 = order_program(b, 1, lanes, or2, &dg);
        b.buf_len[kU] = std::max(b.buf_len[kU], d.head.total_U + std::max({or0.u_extra, or1.u_extra, or2.u_extra}));
    }
    // cuBLASLt, strided and twin programs: the scratch they read or write is sized before the device
    const std::vector<std::vector<char>> sides = base_sides(b);
    long scr_need = 0, twin_pairs = 0, twin_merged = 0;
    double twin_copy = 0;
    rp::Program p_relaid, p_tpair, p_tmerge;
    std::vector<std::vector<TwinGroup>> tg;
    if (a.want("strided"))
        p_relaid = relaid_program(base, scr_need);
    if (a.want("keys") || a.want("twins"))
        tg = twin_groups(base, sides);
    if (a.want("twins")) {
        p_tpair = twin_pair_program(base, tg, lanes, twin_pairs);
        p_tmerge = twin_merge_program(base, sides, tg, lanes, scr_need, twin_copy, twin_merged);
    }
    b.buf_len[kScr] = std::max(b.buf_len[kScr], scr_need);
    if (a.want("fused")) { // the U slots of all chunks side by side, where they fit beside the rest
        long all_u = 0;
        for (const GemmDump::Chunk& c : b.d.chunks)
            all_u += c.u_used;
        long rest = 0;
        for (const long x : b.buf_len)
            rest += x;
        if ((rest - b.buf_len[kU] + all_u) * 8.0 < 70e9)
            b.buf_len[kU] = std::max(b.buf_len[kU], all_u);
    }
    rp::Device dev(b.buf_len, a.device, 16);
    std::printf("   device: %s · dense 8192^3 DGEMM %.1f TF\n", dev.describe().c_str(), dev.dense_tf(8192));

    rp::Options o;
    o.reps = a.reps;
    std::vector<Row> rows;
    const auto timed =
        [&](const char* name, const rp::Program& p, rp::Issue is, const std::string& note, int lt_tuned = 1) {
            rp::Options q = o;
            q.issue = is;
            q.lt_tuned = lt_tuned;
            const rp::Timing t = dev.run(p, q);
            rows.push_back({name, t.best_s, flops(p), note});
            return t;
        };
    // the first chunk's stage-2 output of a variant against the executor's (relative max difference)
    const auto check = [&](rp::Issue is, int lt_tuned = 1) {
        if (base.size() < 2)
            return std::string();
        dev.exec_step(base, 0);
        dev.exec_step(base, 1);
        const std::vector<double> v0 = dev.read({kV, 0}, d.chunks[0].v_used);
        dev.exec_step(base, 0, is, lt_tuned);
        dev.exec_step(base, 1, is, lt_tuned);
        const std::vector<double> v1 = dev.read({kV, 0}, d.chunks[0].v_used);
        std::size_t diff = 0;
        for (std::size_t i = 0; i < v0.size() && i < v1.size(); ++i)
            diff += v0[i] != v1[i];
        char c[96];
        std::snprintf(c,
                      sizeof c,
                      "chunk-0 V vs batched: rel %.1e, %zu of %zu bits differ",
                      max_rel(v0, v1),
                      diff,
                      v0.size());
        return std::string(c);
    };
    std::vector<std::vector<double>> tr_base; // per-run isolated seconds of the base (base / keys)
    rp::Timing tb = timed("base: batched, 4 lanes (the executor)", base, rp::Issue::Batched, "");
    if (a.want("sync")) {
        rp::Options q = o;
        q.sync_steps = true;
        const rp::Timing t = dev.run(base, q);
        rows.push_back({"base, synced per stage (as profiled)", t.gemm_s, fl, "GEMM steps only"});
        if (meas_cols)
            std::printf("   replay synced per stage: %.4f s gemm per apply (run: %.4f s, ratio run/replay %.2f)\n",
                        t.gemm_s,
                        meas_g / meas_cols,
                        meas_g / meas_cols / t.gemm_s);
    }
    if (a.want("base") || a.want("keys"))
        tr_base = dev.per_run(base, std::max(2, a.reps / 2));
    if (a.want("base"))
        shape_report(base, tr_base, a);
    if (a.want("keys"))
        keys_report(base, tg, tr_base, dev, o);
    if (a.want("resched"))
        timed("rescheduled by the replay (check)", resched_program(b, lanes), rp::Issue::Batched, "");
    if (a.want("prune") && dg.g1 + dg.g2 > 0) {
        char note[96];
        std::snprintf(note, sizeof note, "without the %ld + %ld GEMMs no reduction reads", dg.g1, dg.g2);
        const rp::Program pp = pruned_program(b, dg, lanes);
        rows.push_back({"pruned: batched, 4 lanes", dev.run(pp, o).best_s, fl, note});
        rp::Options q = o;
        q.issue = rp::Issue::Grouped;
        rows.push_back({"pruned: grouped GEMM", dev.run(pp, q).best_s, fl, note});
    }
    if (a.want("micro")) {
        std::printf("\n== cuBLAS DGEMM alone (TF): 4096^3 %.2f · 8192^3 %.2f · 16384^3 %.2f\n",
                    dev.dense_tf(4096),
                    dev.dense_tf(8192),
                    dev.dense_tf(16384));
        std::printf("== cuBLAS on square GEMMs (TF): batched call / one call per GEMM / grouped call\n");
        for (int nn : {128, 256, 512, 1024, 2048})
            for (int cnt : {8, 32, 128}) {
                if (static_cast<double>(nn) * nn * cnt * 24 > 12e9)
                    continue;
                std::printf("   %4d^3 x %3d: %6.2f / %6.2f / %6.2f\n",
                            nn,
                            cnt,
                            dev.batch_tf(nn, nn, nn, cnt, 0),
                            dev.batch_tf(nn, nn, nn, cnt, 1),
                            dev.batch_tf(nn, nn, nn, cnt, 2));
            }
    }
    if (a.want("bound")) {
        const rp::Program p = shape_bound_program(b, lanes);
        char note[96];
        std::snprintf(note,
                      sizeof note,
                      "%zu batched calls (wrong result: colours and signs ignored)",
                      p[0].runs.size());
        timed("bound: one batched call per shape over the bond", p, rp::Issue::Batched, note);
    }
    // every chunk's U and V of a variant against the executor's: the values that differ, of all
    const auto check_all = [&](rp::Issue is) {
        std::size_t diff = 0, all = 0;
        for (std::size_t c = 0; c + 1 < base.size() && c / 2 < d.chunks.size(); c += 2) {
            const long nu = d.chunks[c / 2].u_used, nv = d.chunks[c / 2].v_used;
            dev.exec_step(base, c);
            dev.exec_step(base, c + 1);
            const std::vector<double> u0 = dev.read({kU, 0}, nu), v0 = dev.read({kV, 0}, nv);
            dev.exec_step(base, c, is);
            dev.exec_step(base, c + 1, is);
            const std::vector<double> u1 = dev.read({kU, 0}, nu), v1 = dev.read({kV, 0}, nv);
            for (std::size_t i = 0; i < u0.size(); ++i)
                diff += u0[i] != u1[i];
            for (std::size_t i = 0; i < v0.size(); ++i)
                diff += v0[i] != v1[i];
            all += u0.size() + v0.size();
        }
        char c[96];
        std::snprintf(c, sizeof c, "every chunk's U and V vs batched: %zu of %zu values differ", diff, all);
        return std::string(c);
    };
    if (a.want("graph")) {
        rp::Options q = o;
        q.issue = rp::Issue::Graph;
        rp::Timing t = dev.run(base, q);
        char note[256];
        std::snprintf(note, sizeof note, "capture %.2f s; %s", t.capture_s, check_all(rp::Issue::Graph).c_str());
        rows.push_back({"batched, captured as one CUDA graph per pass", t.best_s, fl, note});
        q.sync_steps = true;
        t = dev.run(base, q);
        std::snprintf(note, sizeof note, "GEMM steps with their zero fills; capture %.2f s", t.capture_s);
        rows.push_back({"batched, one CUDA graph per stage, synced", t.gemm_s, fl, note});
    }
    if (a.want("lanes")) {
        for (int L : {1, 2, 8, 16})
            timed(("batched, " + std::to_string(L) + " lanes").c_str(), relane(base, L, false), rp::Issue::Batched, "");
        timed("batched, 4 lanes balanced", relane(base, 4, true), rp::Issue::Batched, "");
        timed("batched, 8 lanes balanced", relane(base, 8, true), rp::Issue::Batched, "");
    }
    if (a.want("single")) {
        for (double thr : {2e9, 2e8, 0.0}) {
            rp::Options q = o;
            q.issue = rp::Issue::Hybrid;
            q.single_flops = thr;
            char nm[96];
            std::snprintf(nm, sizeof nm, "single cublasDgemm from %.0e FLOP per GEMM, 4 lanes", thr);
            rows.push_back({nm, dev.run(base, q).best_s, fl, thr > 0 ? "smaller GEMMs batched" : "every GEMM single"});
        }
    }
    if (a.want("fused")) {
        // the executor's issue with graphs, synced per stage: its GEMM time without the zero fills
        rp::Options q = o;
        q.issue = rp::Issue::Graph;
        q.sync_steps = true;
        const rp::Timing tg = dev.run(base, q);
        rows.push_back({"batched, CUDA graph per stage, GEMM steps only", tg.gemm_s, fl, "the executor's issue"});
        // the stage-1 and stage-2 seconds of a synced pass (the steps alternate)
        const auto stages = [](const rp::Timing& t) {
            double s1 = 0, s2 = 0;
            for (std::size_t i = 0; i < t.step_s.size(); ++i)
                (i % 2 ? s2 : s1) += t.step_s[i];
            char c[64];
            std::snprintf(c, sizeof c, "stage 1 %.1f ms, stage 2 %.1f ms", s1 * 1e3, s2 * 1e3);
            return std::string(c);
        };
        rows.back().note += "; " + stages(tg);
        q.issue = rp::Issue::Fused;
        rp::Timing tf = dev.run(base, q);
        rows.push_back({"fused: one tile kernel per stage, GEMM steps only",
                        tf.gemm_s,
                        fl,
                        stages(tf) + "; " + check(rp::Issue::Fused)});
        long dropped = 0;
        bool plain = true;
        const rp::Program sp = sigma_program(b, true, dropped, plain);
        if (plain) {
            q.issue = rp::Issue::Fused;
            // the occupancy the tile kernel's registers allow, and the shared-memory carveout
            for (const int mb : {0, 4, 5})
                for (const int co : {-1, 100}) {
                    q.tile_min_blocks = mb;
                    q.tile_carveout = co;
                    const rp::Timing t = dev.run(sp, q);
                    char nm[96];
                    std::snprintf(nm, sizeof nm, "fused into sigma, min blocks %d, carveout %d", mb, co);
                    rows.push_back({nm, t.gemm_s, flops(sp), stages(t)});
                }
            q.tile_min_blocks = 4; // the executor's
            q.tile_carveout = -1;
            tf = dev.run(sp, q);
            // the same with every chunk's stages as one step each, the chunks' U slots side by side:
            // what the chunking costs the fused stages
            long all_u = 0;
            for (const GemmDump::Chunk& c : d.chunks)
                all_u += c.u_used;
            long dropped_one = 0;
            const rp::Program spu = all_u <= b.buf_len[kU]
                                        ? sigma_program(b, true, dropped_one, plain, /*distinct_u=*/true)
                                        : rp::Program{};
            rp::Program one(2);
            for (std::size_t s = 0; s < spu.size(); ++s) {
                rp::Step& dst = one[s % 2];
                const rp::Step& src = spu[s];
                const int base = static_cast<int>(dst.a.size());
                for (rp::Run r : src.runs) {
                    r.lo += base;
                    r.hi += base;
                    dst.runs.push_back(r);
                }
                dst.a.insert(dst.a.end(), src.a.begin(), src.a.end());
                dst.b.insert(dst.b.end(), src.b.begin(), src.b.end());
                dst.c.insert(dst.c.end(), src.c.begin(), src.c.end());
            }
            one[1].zero = {kSig, 0};
            one[1].zero_len = d.head.total_sig;
            const rp::Timing t1 = spu.empty() ? rp::Timing{} : dev.run(one, q);
            char n1[160];
            std::snprintf(n1, sizeof n1, "%zu chunks as one (the chunking's cost)", sp.size() / 2);
            rows.push_back({"fused into sigma, one step per stage, GEMM steps only", t1.gemm_s, flops(one), n1});
            // chunk 0 against the executor's V reduced on the host (the GEMM-fed reductions only)
            long dropped_check = 0;
            const rp::Program sc = sigma_program(b, false, dropped_check, plain);
            dev.exec_step(base, 0);
            dev.exec_step(base, 1);
            const std::vector<double> v0 = dev.read({kV, 0}, d.chunks[0].v_used);
            std::vector<double> ref(static_cast<std::size_t>(d.head.total_sig), 0.0);
            for (int r = d.chunks[0].red_lo; r < d.chunks[0].red_hi; ++r) {
                const GemmDump::RedRun& rr = d.redrun[static_cast<std::size_t>(r)];
                for (int e = rr.lo; e < rr.hi; ++e) {
                    const GemmDump::Red& x = d.red[static_cast<std::size_t>(e)];
                    if (!x.from_u)
                        for (long i = 0; i < rr.len; ++i)
                            ref[static_cast<std::size_t>(rr.s_off + i)] +=
                                x.zeta * v0[static_cast<std::size_t>(x.v_off + i)];
                }
            }
            rp::Options q1 = o;
            q1.issue = rp::Issue::Fused;
            q1.reps = 1;
            const rp::Program first{sc.at(0), sc.at(1)};
            dev.run(first, q1);
            const std::vector<double> s0 = dev.read({kSig, 0}, d.head.total_sig);
            char note[200];
            std::snprintf(note,
                          sizeof note,
                          "no V, no reduction; %ld stage-2 GEMMs without a reader dropped; chunk-0 sigma vs the "
                          "executor's V reduced: rel %.1e",
                          dropped,
                          max_rel(ref, s0));
            rows.push_back({"fused into sigma: stage 2 per sigma block, GEMM steps only",
                            tf.gemm_s,
                            flops(sp),
                            std::string(note) + "; " + stages(tf)});
        }
        else
            rows.push_back({"fused into sigma", 0.0, 0.0, "skipped: the reductions are not plain"});
    }
    if (a.want("presum")) {
        double rd = 0, wr = 0;
        const rp::Gather g = gather_of(b, rd, wr);
        const double t = dev.run_gather(g, a.reps);
        char note[200];
        std::snprintf(note,
                      sizeof note,
                      "%zu groups in %zu chunks; read %.2f G, written %.2f G elements: %.0f GB/s",
                      g.soff.size(),
                      g.chunk_lo.size() - 1,
                      rd * 1e-9,
                      wr * 1e-9,
                      t > 0 ? (rd + wr) * 8.0 / t * 1e-9 : 0.0);
        rows.push_back({"pre-sums (the gather kernel, one launch per chunk)", t, 0.0, note, false});
    }
    if (a.want("sigma")) { // the executor's fused issue alone: stage 2 straight into σ, min blocks 4
        long dropped = 0;
        bool plain = true;
        const rp::Program sp = sigma_program(b, true, dropped, plain);
        if (plain) {
            rp::Options q = o;
            q.issue = rp::Issue::Fused;
            q.sync_steps = true;
            q.tile_min_blocks = 4;
            q.tile_carveout = -1;
            const rp::Timing t = dev.run(sp, q);
            double s1 = 0, s2 = 0;
            for (std::size_t i = 0; i < t.step_s.size(); ++i)
                (i % 2 ? s2 : s1) += t.step_s[i];
            char note[64];
            std::snprintf(note, sizeof note, "stage 1 %.1f ms, stage 2 %.1f ms", s1 * 1e3, s2 * 1e3);
            rows.push_back({"fused into sigma, min blocks 4, carveout -1", t.gemm_s, flops(sp), note});
        }
        else
            rows.push_back({"fused into sigma", 0.0, 0.0, "skipped: the reductions are not plain"});
    }
    if (a.want("grouped")) {
        timed("grouped GEMM per colour (cublasDgemmGroupedBatched)", base, rp::Issue::Grouped, "");
        // check: the first chunk's stage-2 output equals the batched one
        if (!base.empty()) {
            dev.exec_step(base, 0);
            dev.exec_step(base, 1);
            const std::vector<double> v0 = dev.read({kV, 0}, d.chunks[0].v_used);
            dev.exec_step(base, 0, rp::Issue::Grouped);
            dev.exec_step(base, 1, rp::Issue::Grouped);
            const std::vector<double> v1 = dev.read({kV, 0}, d.chunks[0].v_used);
            char chk[64];
            std::snprintf(chk, sizeof chk, "chunk-0 V vs batched: rel %.1e", max_rel(v0, v1));
            rows.back().note = chk;
        }
    }
    if (a.want("stack")) {
        char n1[160], n2[160], n12[160];
        std::snprintf(n1,
                      sizeof n1,
                      "stage-1 GEMMs %ld -> %ld; gather %.1f MB per apply",
                      st1.in1,
                      st1.out1,
                      st1.gather_bytes * 1e-6);
        std::snprintf(n2, sizeof n2, "stage-2 GEMMs %ld -> %ld", st2.in2, st2.out2);
        std::snprintf(n12, sizeof n12, "%ld -> %ld and %ld -> %ld", st12.in1, st12.out1, st12.in2, st12.out2);
        timed("stacked stage 1", p_st1, rp::Issue::Batched, n1);
        timed("stacked stage 2", p_st2, rp::Issue::Batched, n2);
        timed("stacked both", p_st12, rp::Issue::Batched, n12);
        timed("stacked both, grouped GEMM", p_st12, rp::Issue::Grouped, n12);
        timed("stacked both, as one CUDA graph per pass", p_st12, rp::Issue::Graph, n12);
        {
            // the stacked GEMMs as blocks of the tile kernel, the stages timed apart (compare "fused: one tile
            // kernel per stage")
            rp::Options q = o;
            q.issue = rp::Issue::Fused;
            q.sync_steps = true;
            q.tile_min_blocks = 4;
            const auto stages = [](const rp::Timing& t) {
                double s1 = 0, s2 = 0;
                for (std::size_t i = 0; i < t.step_s.size(); ++i)
                    (i % 2 ? s2 : s1) += t.step_s[i];
                char c[64];
                std::snprintf(c, sizeof c, "stage 1 %.1f ms, stage 2 %.1f ms", s1 * 1e3, s2 * 1e3);
                return std::string(c);
            };
            const rp::Timing t1 = dev.run(p_st1, q);
            rows.push_back(
                {"stacked stage 1, tile kernel", t1.gemm_s, flops(p_st1), std::string(n1) + "; " + stages(t1)});
            const rp::Timing t12 = dev.run(p_st12, q);
            rows.push_back(
                {"stacked both, tile kernel", t12.gemm_s, flops(p_st12), std::string(n12) + "; " + stages(t12)});
        }
        double pm = 0;
        for (const auto& [k, v] : bd.chans)
            pm += v;
        std::printf(
            "   bands: %zu Ψ blocks in %zu (L, R) sector bands, %ld L and %ld R sectors, %.2f channels per band\n",
            d.psi.size(),
            bd.chans.size(),
            bd.nl,
            bd.nr,
            pm / std::max<std::size_t>(1, bd.chans.size()));
        char nb[200];
        std::snprintf(nb,
                      sizeof nb,
                      "%ld -> %ld and %ld -> %ld; FLOPs x%.3f (idle channels)",
                      bs.in1,
                      bs.out1,
                      bs.in2,
                      bs.out2,
                      bs.flops_out / std::max(1.0, bs.flops_in));
        timed("bands (channel-interleaved layout)", p_band, rp::Issue::Batched, nb);
        timed("bands, as one CUDA graph per pass", p_band, rp::Issue::Graph, nb);
    }
    if (a.want("order")) {
        for (auto [pp, os, nm] : {std::tuple{&p_or1, &or1, "order: other order where it saves FLOPs"},
                                  std::tuple{&p_or2, &or2, "order where it saves FLOPs, pruned"},
                                  std::tuple{&p_or0, &or0, "order: other order on every chain"}}) {
            char note[200];
            std::snprintf(note,
                          sizeof note,
                          "%ld of %ld chains, chain GFLOP %.2f -> %.2f, U +%.1f MB",
                          os->swapped,
                          os->chains,
                          os->f_before * 1e-9,
                          os->f_after * 1e-9,
                          os->u_extra * 8e-6);
            timed(nm, *pp, rp::Issue::Batched, note);
        }
    }
    if (a.want("lt")) {
        const rp::LtTuning lt = dev.tune_lt(base, a.lt_top, std::max(2, a.reps / 2));
        char note[320];
        std::snprintf(note,
                      sizeof note,
                      "%d keys, %d unsupported, %d candidates timed, fastest not the first at %d; search %.1f s; "
                      "per key one run alone: batched %.2f ms, first %.2f ms, fastest %.2f ms",
                      lt.keys,
                      lt.unsupported,
                      lt.candidates,
                      lt.not_first,
                      lt.search_s,
                      lt.batched_s * 1e3,
                      lt.first_s * 1e3,
                      lt.best_s * 1e3);
        std::printf("   cuBLASLt search: %s\n", note);
        timed("cuBLASLt pointer array, heuristic's first algorithm", base, rp::Issue::Lt, check(rp::Issue::Lt, 0), 0);
        timed("cuBLASLt pointer array, fastest of the candidates", base, rp::Issue::Lt, check(rp::Issue::Lt, 1), 1);
        rows.back().note += std::string("; ") + note;
        timed("cuBLASLt where it beats batched (per key, alone)", base, rp::Issue::Lt, check(rp::Issue::Lt, 2), 2);
    }
    if (a.want("strided")) {
        const rp::StrideStats s0 = dev.strides(base), s1 = dev.strides(p_relaid);
        auto share = [](const rp::StrideStats& x) {
            char n[200];
            std::snprintf(
                n,
                sizeof n,
                "strided runs %ld of %ld (%.1f%% of the entries, %.1f%% of the FLOPs); A %ld, B %ld, C %ld runs",
                x.strided_runs,
                x.runs,
                x.entries ? 100.0 * x.strided_entries / x.entries : 0.0,
                x.flops > 0 ? 100.0 * x.strided_flops / x.flops : 0.0,
                x.a_ok,
                x.b_ok,
                x.c_ok);
            return std::string(n);
        };
        std::printf("   strides as dumped: %s\n   strides with C laid out per run: %s\n",
                    share(s0).c_str(),
                    share(s1).c_str());
        timed("strided batched where a run steps by strides",
              base,
              rp::Issue::Strided,
              share(s0) + "; " + check(rp::Issue::Strided));
        timed("strided, C laid out per run (layout free)", p_relaid, rp::Issue::Strided, share(s1));
        timed("strided everywhere, A/B/C gathered", base, rp::Issue::Gather, check(rp::Issue::Gather));
        timed("strided everywhere, C laid out, A/B gathered", p_relaid, rp::Issue::Gather, "");
        if (a.want("lt")) {
            dev.tune_lt(p_relaid, a.lt_top, std::max(2, a.reps / 2));
            timed("cuBLASLt fastest, strided where it steps, C laid out", p_relaid, rp::Issue::LtStrided, "");
            dev.tune_lt(base, a.lt_top, std::max(2, a.reps / 2));
            timed("cuBLASLt fastest, strided where it steps", base, rp::Issue::LtStrided, check(rp::Issue::LtStrided));
        }
    }
    if (a.want("twins")) {
        char n1[160], n2[200];
        std::snprintf(n1, sizeof n1, "%ld twin pairs as grouped GEMMs of two groups", twin_pairs);
        std::snprintf(n2,
                      sizeof n2,
                      "%ld runs merged into their twin, operand copies %.1f MB (%.1f MB slots)",
                      twin_merged,
                      twin_copy * 8e-6,
                      scr_need * 8e-6);
        timed("twins: each pair one grouped GEMM", p_tpair, rp::Issue::Twins, n1);
        timed("twins: adjacent on the next lane, batched (same calls)",
              relane(p_tpair, lanes, false),
              rp::Issue::Batched,
              n1);
        timed("twins: merged through transposed operand copies", p_tmerge, rp::Issue::Batched, n2);
        timed("twins merged, 8 lanes", relane(p_tmerge, 8, false), rp::Issue::Batched, n2);
        if (a.want("lt")) {
            dev.tune_lt(p_tmerge, a.lt_top, std::max(2, a.reps / 2));
            timed("twins merged, cuBLASLt fastest", p_tmerge, rp::Issue::Lt, n2);
            timed("twins merged, cuBLASLt where it beats batched", p_tmerge, rp::Issue::Lt, n2, 2);
            timed("twins merged, 8 lanes, cuBLASLt where it beats batched",
                  relane(p_tmerge, 8, false),
                  rp::Issue::Lt,
                  n2,
                  2);
        }
    }
    if (a.want("cutensor") && rp::Device::cutensor_version()) {
        std::string pr = dev.cutensor_probe();
        for (std::size_t i; (i = pr.find('\n')) != std::string::npos; pr.erase(0, i + 1))
            std::printf("   cuTENSOR probe: %s\n", pr.substr(0, i).c_str());
    }
    if ((a.want("cutensor") || a.want("term")) && rp::Device::cutensor_version()) {
        const std::vector<std::tuple<CtForm, bool, const char*>> forms{
            {CtForm::Batch, false, "cuTENSOR block-sparse, terms as a batch mode"},
            {CtForm::Fold, false, "cuTENSOR block-sparse, terms as diagonal blocks"},
            {CtForm::Fold, true, "cuTENSOR block-sparse, terms as diagonal blocks, reproducible"},
            {CtForm::Diag, false, "cuTENSOR block-sparse, one block per GEMM"}};
        for (const auto& [form, repro, name] : forms) {
            if (!a.want("cutensor"))
                break;
            CtStats cs;
            const std::vector<rp::BsStep> ct = ct_program(b, form, cs);
            const rp::BsTiming t = dev.run_cutensor(ct, o, repro);
            char note[400];
            std::snprintf(note,
                          sizeof note,
                          "%ld contractions of %ld GEMMs, setup %.2f s, workspace %.1f MB%s%s; unknown sectors %ld, "
                          "conflicts %ld, duplicate blocks %ld",
                          cs.contractions,
                          cs.entries,
                          t.setup_s,
                          t.workspace * 1e-6,
                          t.failed ? ", REFUSED: " : "",
                          t.failed ? (std::to_string(t.failed) + "x " + t.error).c_str() : "",
                          cs.unknown,
                          cs.conflict,
                          cs.dup);
            rows.push_back({name, t.failed ? 0.0 : t.t.best_s, fl, note});
            if (!t.failed && !ct.empty()) {
                dev.exec_step(base, 0);
                dev.exec_step(base, 1);
                const std::vector<double> u0 = dev.read({kU, 0}, d.chunks[0].u_used);
                const std::vector<double> v0 = dev.read({kV, 0}, d.chunks[0].v_used);
                dev.exec_cutensor_step(ct, 0, repro);
                const std::vector<double> u1 = dev.read({kU, 0}, d.chunks[0].u_used);
                dev.exec_cutensor_step(ct, 1, repro);
                const std::vector<double> v1 = dev.read({kV, 0}, d.chunks[0].v_used);
                char chk[96];
                std::snprintf(chk,
                              sizeof chk,
                              "; chunk-0 vs batched: U rel %.1e, V rel %.1e",
                              max_rel(u0, u1),
                              max_rel(v0, v1));
                rows.back().note += chk;
                if (max_rel(u0, u1) > 1e-10 || max_rel(v0, v1) > 1e-10)
                    rows.back().note += " (WRONG RESULT: the sector structure does not hold)";
            }
        }
        if (a.want("term")) {
            CtStats cs;
            std::vector<rp::BsStep> ct;
            rp::Program gp;
            double tfl = 0;
            term_programs(b, a.term_units, ct, gp, cs, tfl);
            const rp::BsTiming t = dev.run_cutensor(ct, o, false);
            const rp::Timing g = dev.run(gp, o);
            char note[300];
            std::snprintf(note,
                          sizeof note,
                          "%d units of chunk 0: %ld contractions of %ld GEMMs, setup %.2f s%s%s",
                          a.term_units,
                          cs.contractions,
                          cs.entries,
                          t.setup_s,
                          t.failed ? ", REFUSED: " : "",
                          t.failed ? (std::to_string(t.failed) + "x " + t.error).c_str() : "");
            rows.push_back(
                {"cuTENSOR block-sparse, one contraction per term", t.failed ? 0.0 : t.t.best_s, tfl, note, false});
            rows.push_back({"  the same terms batched, 4 lanes", g.best_s, tfl, "", false});
        }
    }
    else if (a.want("cutensor"))
        std::printf("   cuTENSOR: not built in\n");

    // the base again after the variants: the first timing can run on a cold device; the faster of
    // the two is the reference
    {
        const rp::Timing t2 = dev.run(base, o);
        rows.push_back({"base again, after the variants", t2.best_s, fl, ""});
        if (t2.best_s < tb.best_s)
            tb = t2;
    }
    std::printf("\n== variants (best of %d passes over the bond's applies; GEMM work %.3f GFLOP; speedups against the "
                "faster base)\n",
                a.reps,
                fl * 1e-9);
    std::printf("   %-58s %10s %8s %8s  %s\n", "variant", "ms", "TF", "speedup", "note");
    for (const Row& r : rows) {
        char sp[16] = "-";
        if (r.whole && r.secs > 0)
            std::snprintf(sp, sizeof sp, "%.2f", tb.best_s / r.secs);
        std::printf("   %-58s %10.3f %8.2f %8s  %s\n",
                    r.name.c_str(),
                    r.secs * 1e3,
                    r.secs > 0 ? r.flops / r.secs / 1e12 : 0.0,
                    sp,
                    r.note.c_str());
    }
    if (!a.csv.empty()) {
        const std::string fn = a.csv + "_variants.csv";
        if (std::FILE* f = std::fopen(fn.c_str(), "w")) {
            std::fprintf(f, "variant,seconds,flops,note\n");
            for (const Row& r : rows)
                std::fprintf(f, "\"%s\",%.6e,%.6e,\"%s\"\n", r.name.c_str(), r.secs, r.flops, r.note.c_str());
            std::fclose(f);
        }
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    }
    catch (const std::exception& e) {
        std::fprintf(stderr, "compop_gemm_replay: %s\n", e.what());
        return 1;
    }
}
