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

// The GEMM dump (matvec/gemm_dump.hpp): the selection of the dumped executors, the file writer and
// the reader. A file is a sequence of sections: an 8-byte tag, the element count and the element
// size (int64 each), then the elements.
#include "compop/matvec/gemm_dump.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <type_traits>

#include "compop/comm/mpi.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/util/config.hpp"

namespace compop {

namespace {

int g_sweep = -1, g_bond = -1, g_seq = 0;
bool g_fwd = true;

// A comma-separated list of integers from the environment; `dflt` when it is unset or empty.
std::vector<int> env_list(const char* name, std::vector<int> dflt) {
    const char* v = std::getenv(name);
    if (!v || !*v)
        return dflt;
    std::vector<int> out;
    std::stringstream ss(v);
    std::string tok;
    while (std::getline(ss, tok, ','))
        if (!tok.empty())
            out.push_back(std::atoi(tok.c_str()));
    return out;
}

bool listed(const std::vector<int>& l, int x) {
    return l.empty() || std::find(l.begin(), l.end(), x) != l.end();
}

template <class T>
void put(std::FILE* f, const char* tag, const std::vector<T>& v) {
    char t[8] = {};
    std::strncpy(t, tag, sizeof t);
    const std::int64_t n = static_cast<std::int64_t>(v.size()), sz = sizeof(T);
    if (std::fwrite(t, 1, 8, f) != 8 || std::fwrite(&n, sizeof n, 1, f) != 1 || std::fwrite(&sz, sizeof sz, 1, f) != 1
        || (n && std::fwrite(v.data(), sizeof(T), v.size(), f) != v.size()))
        throw std::runtime_error("gemm dump: write failed");
}

// The term unit of every plan entry of one kind (k = 0 g1, 1 g2, 2 red), −1 without unit ranges.
std::vector<std::int32_t> unit_of(const MatvecPlan& p, int k, std::size_t n) {
    std::vector<std::int32_t> u(n, -1);
    for (std::size_t i = 0; i < p.units.size(); ++i) {
        const long lo = p.units[i][static_cast<std::size_t>(k)];
        const long hi = i + 1 < p.units.size() ? p.units[i + 1][static_cast<std::size_t>(k)] : static_cast<long>(n);
        for (long e = lo; e < hi && e < static_cast<long>(n); ++e)
            u[static_cast<std::size_t>(e)] = static_cast<std::int32_t>(i);
    }
    return u;
}

GemmDump::Run dump_run(const GemmRun& r) {
    return {r.alpha, r.color, r.lo, r.hi, r.lane, r.join ? 1 : 0, r.trans ? 1 : 0, r.m, r.n, r.k, r.op_ld};
}

} // namespace

void gemm_dump_bond(int sweep, bool fwd, int bond) {
    g_sweep = sweep;
    g_fwd = fwd;
    g_bond = bond;
    g_seq = 0;
}

std::string gemm_dump_target() {
    const int s = compop_cfg().gemm_dump;
    if (s <= 0 || g_sweep + 1 != s)
        return {};
    static const std::vector<int> bonds = env_list("COMPOP_GEMM_DUMP_BONDS", {});
    static const std::vector<int> ranks = env_list("COMPOP_GEMM_DUMP_RANKS", {0});
    const int rank = compop_mpi().rank;
    if (!listed(bonds, g_bond) || !listed(ranks, rank))
        return {};
    char buf[96];
    std::snprintf(buf, sizeof buf, "gemm_s%d_%c%d_r%d_%d.gdump", s, g_fwd ? 'f' : 'b', g_bond, rank, g_seq++);
    return buf;
}

void gemm_dump_write(const std::string& path,
                     const MatvecPlan& p,
                     const ExecSchedule& s,
                     const GemmDumpRoutes& routes,
                     int lanes,
                     int kcap) {
    GemmDump d;
    d.head.rank = compop_mpi().rank;
    d.head.nranks = compop_mpi().size;
    d.head.sweep = g_sweep + 1;
    d.head.fwd = g_fwd ? 1 : 0;
    d.head.bond = g_bond;
    d.head.sym = p.spin_adapted ? 1 : 0;
    d.head.lanes = lanes;
    d.head.kcap = kcap;
    d.head.total_psi = p.total_psi;
    d.head.total_U = p.total_U;
    d.head.total_V = p.total_V;
    d.head.total_sig = p.total_sig;
    d.head.window_doubles = p.window_doubles;
    d.head.form_resident = p.form_resident ? 1 : 0;

    const auto at = [](const std::vector<std::int32_t>& v, std::size_t i) { return i < v.size() ? v[i] : 0; };
    for (std::size_t i = 0; i < p.ops.size(); ++i) {
        std::int32_t fam = -1;
        if (i < p.op_tag.size())
            fam = p.op_tag[i][1];
        else if (const auto it = p.op_fam_dbg.find(p.ops[i].host); it != p.op_fam_dbg.end())
            fam = it->second;
        d.ops.push_back({p.ops[i].size,
                         at(routes.route, i),
                         at(routes.transposed, i),
                         i < p.op_formed.size() ? static_cast<std::int32_t>(p.op_formed[i]) : 0,
                         fam});
    }
    for (const PsiLayout::Blk& b : p.psi.blk)
        d.psi.push_back({b.off, b.cc, b.li, b.rj, b.rows, b.cols, 0});
    for (std::size_t c = 0; c < s.chunks.size(); ++c) {
        const ExecChunk& e = s.chunks[c];
        const MatvecPlan::Chunk& pc = p.chunks[c];
        d.chunks.push_back({e.u_used,
                            e.v_used,
                            e.win_doubles,
                            e.g1_lo,
                            e.g1_hi,
                            e.g2_lo,
                            e.g2_hi,
                            e.red_lo,
                            e.red_hi,
                            pc.w_lo,
                            pc.w_hi});
    }
    for (std::size_t w = 0; w < p.cwin_op.size(); ++w)
        d.win.push_back({p.cwin_off[w], p.cwin_op[w], 0});
    for (const GemmRun& r : s.g1) {
        d.g1run.push_back(dump_run(r));
        d.g1side.push_back(r.op_left ? 1 : 0);
    }
    for (const GemmRun& r : s.g2) {
        d.g2run.push_back(dump_run(r));
        d.g2side.push_back(r.op_left ? 1 : 0);
    }

    const std::vector<std::int32_t> u1 = unit_of(p, 0, p.g1.size()), u2 = unit_of(p, 1, p.g2.size()),
                                    ur = unit_of(p, 2, p.red.size());
    d.g1.reserve(s.g1_order.size());
    for (int i : s.g1_order) {
        const MatvecPlan::G1& e = p.g1[static_cast<std::size_t>(i)];
        d.g1.push_back({e.a_off,
                        e.u_off,
                        e.sgn,
                        i,
                        u1[static_cast<std::size_t>(i)],
                        e.color,
                        e.rows,
                        e.cols,
                        e.k,
                        e.a_ld,
                        e.b_op,
                        e.b_ld,
                        e.transB ? 1 : 0});
    }
    d.g2.reserve(s.g2_order.size());
    for (int i : s.g2_order) {
        const MatvecPlan::G2& e = p.g2[static_cast<std::size_t>(i)];
        d.g2.push_back({e.b_off,
                        e.v_off,
                        e.sgn,
                        i,
                        u2[static_cast<std::size_t>(i)],
                        e.color,
                        e.rows,
                        e.cols,
                        e.k,
                        e.a_op,
                        e.a_ld,
                        e.transA ? 1 : 0,
                        e.b_v     ? 2
                        : e.b_psi ? 1
                                  : 0});
    }
    for (const ReduceRun& r : s.red)
        d.redrun.push_back({r.s_off, r.len, r.lo, r.hi, 0});
    d.red.reserve(s.red_order.size());
    for (int i : s.red_order) {
        const MatvecPlan::Red& e = p.red[static_cast<std::size_t>(i)];
        d.red.push_back(
            {e.v_off, e.s_off, e.zeta, i, ur[static_cast<std::size_t>(i)], e.rows, e.cols, e.from_u ? 1 : 0, 0});
    }
    for (const ReduceRun& r : s.pre)
        d.prerun.push_back({r.s_off, r.len, r.lo, r.hi, 0});
    d.pre.reserve(s.pre_order.size());
    for (int i : s.pre_order) {
        const MatvecPlan::Red& e = p.pre[static_cast<std::size_t>(i)];
        d.pre.push_back({e.v_off, e.s_off, e.zeta, i, -1, e.rows, e.cols, e.from_psi ? 2 : 1, 0});
    }

    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f)
        throw std::runtime_error("gemm dump: cannot open " + path);
    const std::vector<GemmDump::Header> head{d.head};
    put(f, "CPGDUMP", head);
    put(f, "ops", d.ops);
    put(f, "psi", d.psi);
    put(f, "chunks", d.chunks);
    put(f, "win", d.win);
    put(f, "g1run", d.g1run);
    put(f, "g2run", d.g2run);
    put(f, "g1side", d.g1side);
    put(f, "g2side", d.g2side);
    put(f, "g1", d.g1);
    put(f, "g2", d.g2);
    put(f, "redrun", d.redrun);
    put(f, "red", d.red);
    if (!d.pre.empty()) {
        put(f, "prerun", d.prerun);
        put(f, "pre", d.pre);
    }
    std::fclose(f);
}

void gemm_dump_measured(const std::string& path, const GemmDump::Meas& m) {
    std::FILE* f = std::fopen(path.c_str(), "ab");
    if (!f)
        return;
    put(f, "meas", std::vector<GemmDump::Meas>{m});
    std::fclose(f);
}

GemmDump gemm_dump_read(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f)
        throw std::runtime_error("gemm dump: cannot open " + path);
    GemmDump d;
    bool head = false;
    for (;;) {
        char t[9] = {};
        std::int64_t n = 0, sz = 0;
        if (std::fread(t, 1, 8, f) != 8)
            break;
        if (std::fread(&n, sizeof n, 1, f) != 1 || std::fread(&sz, sizeof sz, 1, f) != 1 || n < 0) {
            std::fclose(f);
            throw std::runtime_error("gemm dump: truncated section in " + path);
        }
        const auto get = [&](auto& v) {
            using T = typename std::remove_reference_t<decltype(v)>::value_type;
            if (sz != static_cast<std::int64_t>(sizeof(T)))
                throw std::runtime_error(std::string("gemm dump: element size of section ") + t + " differs");
            const std::size_t at = v.size();
            v.resize(at + static_cast<std::size_t>(n));
            if (n
                && std::fread(v.data() + at, sizeof(T), static_cast<std::size_t>(n), f) != static_cast<std::size_t>(n))
                throw std::runtime_error(std::string("gemm dump: truncated section ") + t);
        };
        const std::string tag(t);
        try {
            if (tag == "CPGDUMP") {
                std::vector<GemmDump::Header> h;
                get(h);
                if (h.size() != 1 || h[0].version < 1 || h[0].version > GemmDump::kVersion)
                    throw std::runtime_error("gemm dump: unknown version");
                d.head = h[0];
                head = true;
            }
            else if (tag == "ops")
                get(d.ops);
            else if (tag == "psi")
                get(d.psi);
            else if (tag == "chunks")
                get(d.chunks);
            else if (tag == "win")
                get(d.win);
            else if (tag == "g1run")
                get(d.g1run);
            else if (tag == "g2run")
                get(d.g2run);
            else if (tag == "g1side")
                get(d.g1side);
            else if (tag == "g2side")
                get(d.g2side);
            else if (tag == "g1")
                get(d.g1);
            else if (tag == "g2")
                get(d.g2);
            else if (tag == "redrun")
                get(d.redrun);
            else if (tag == "red")
                get(d.red);
            else if (tag == "prerun")
                get(d.prerun);
            else if (tag == "pre")
                get(d.pre);
            else if (tag == "meas")
                get(d.meas);
            else if (std::fseek(f, static_cast<long>(n * sz), SEEK_CUR) != 0)
                throw std::runtime_error("gemm dump: bad section " + tag);
        }
        catch (...) {
            std::fclose(f);
            throw;
        }
    }
    std::fclose(f);
    if (!head)
        throw std::runtime_error("gemm dump: " + path + " has no header");
    d.g1side.resize(d.g1run.size(), 0);
    d.g2side.resize(d.g2run.size(), 1);
    return d;
}

} // namespace compop
