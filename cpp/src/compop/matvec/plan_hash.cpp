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

// The plan fingerprint: one hash over everything the executor reads from a compiled plan.
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "compop/comm/mpi.hpp"
#include "compop/matvec/plan.hpp"

namespace compop {

namespace {

// FNV-1a over the field values as 64-bit integers (never over struct bytes, whose padding is
// undefined), so the hash does not depend on the width a field is stored in.
struct Fnv {
    std::uint64_t h = 1469598103934665603ull;
    void u(std::uint64_t x) {
        for (int i = 0; i < 8; ++i)
            h = (h ^ ((x >> (8 * i)) & 0xffu)) * 1099511628211ull;
    }
    void i(long long x) { u(static_cast<std::uint64_t>(x)); }
    void d(double x) { u(std::bit_cast<std::uint64_t>(x)); }
};

bool plan_hash_on() {
    static const bool on = [] {
        const char* v = std::getenv("COMPOP_PLAN_HASH");
        return v && *v && std::strcmp(v, "0") != 0;
    }();
    return on;
}

} // namespace

std::uint64_t plan_fingerprint(const MatvecPlan& p) {
    Fnv f;
    f.i(p.total_psi);
    f.i(p.total_U);
    f.i(p.total_V);
    f.i(p.total_sig);
    f.i(static_cast<long long>(p.ops.size()));
    for (const OperandHandle& o : p.ops) {
        f.i(static_cast<int>(o.size));
        // the operand's identity without its generation: the generation numbers instances, the
        // structure (block slot, family, view, key, sector pair) is what the plan reads
        const OperandId& id = o.id;
        if (!id.named()) {
            f.i(-1);
            continue;
        }
        f.i(id.op.blk.side);
        f.i(id.op.blk.site);
        f.i(static_cast<int>(id.op.fam));
        f.i(id.op.view);
        for (int k = 0; k < 4; ++k)
            f.i(id.op.key[k]);
        f.i(id.bra);
        f.i(id.ket);
        f.i(o.off);
    }
    for (long x : p.op_fam)
        f.i(x);
    f.i(static_cast<long long>(p.op_formed.size()));
    for (char c : p.op_formed)
        f.i(c);
    for (int side = 0; side < 2; ++side) { // Ψ, then σ: they share the layout
        f.i(static_cast<long long>(p.psi.blk.size()));
        for (const PsiLayout::Blk& b : p.psi.blk) {
            f.i(b.off);
            f.i(b.rows);
            f.i(b.cols);
        }
    }
    f.i(static_cast<long long>(p.g1.size()));
    for (const MatvecPlan::G1& e : p.g1) {
        f.i(e.color);
        f.i(e.rows);
        f.i(e.cols);
        f.i(e.k);
        f.i(e.a_off);
        f.i(e.a_ld);
        f.d(e.sgn);
        f.i(e.b_op);
        f.i(e.b_ld);
        f.i(e.transB);
        f.i(e.u_off);
        f.i(e.op_left);
        if (p.sub_blocks)
            f.i(e.b_row);
    }
    f.i(static_cast<long long>(p.g2.size()));
    for (const MatvecPlan::G2& e : p.g2) {
        f.i(e.color);
        f.i(e.rows);
        f.i(e.cols);
        f.i(e.k);
        f.i(e.a_op);
        f.i(e.a_ld);
        f.i(e.transA);
        f.i(e.b_off);
        f.i(e.v_off);
        f.d(e.sgn);
        f.i(e.b_psi);
        f.i(e.op_right);
        if (p.sub_blocks)
            f.i(e.a_row);
        if (e.b_v) // a plan without pre-sums keeps its fingerprint
            f.i(2);
    }
    f.i(static_cast<long long>(p.red.size()));
    for (const MatvecPlan::Red& e : p.red) {
        f.i(e.v_off);
        f.i(e.s_off);
        f.i(e.rows);
        f.i(e.cols);
        f.d(e.zeta);
        f.i(e.from_u);
        if (p.sub_blocks)
            for (int x : {e.r0, e.c0, e.s_rows, e.s_cols})
                f.i(x);
    }
    if (!p.pre.empty()) {
        f.i(static_cast<long long>(p.pre.size()));
        for (const MatvecPlan::Red& e : p.pre) {
            f.i(e.v_off);
            f.i(e.s_off);
            f.i(e.rows);
            f.i(e.cols);
            f.d(e.zeta);
            f.i(e.from_u);
            f.i(e.from_psi);
        }
        for (const MatvecPlan::Chunk& c : p.chunks) {
            f.i(c.pre_lo);
            f.i(c.pre_hi);
        }
    }
    f.i(static_cast<long long>(p.chunks.size()));
    for (const MatvecPlan::Chunk& c : p.chunks) {
        for (long long x : {static_cast<long long>(c.g1_lo),
                            static_cast<long long>(c.g1_hi),
                            static_cast<long long>(c.g2_lo),
                            static_cast<long long>(c.g2_hi),
                            static_cast<long long>(c.red_lo),
                            static_cast<long long>(c.red_hi),
                            static_cast<long long>(c.u_used),
                            static_cast<long long>(c.v_used),
                            static_cast<long long>(c.w_lo),
                            static_cast<long long>(c.w_hi),
                            static_cast<long long>(c.f_lo),
                            static_cast<long long>(c.f_hi)})
            f.i(x);
        f.i(c.win_doubles);
    }
    f.i(static_cast<long long>(p.form.size()));
    for (const MatvecPlan::Form& e : p.form) {
        f.i(e.out_op);
        f.i(e.src_op);
        f.d(e.w);
        f.i(e.transpose);
        f.i(e.rows);
        f.i(e.cols);
        f.i(e.stride);
        f.i(e.woff);
        f.i(e.nm);
    }
    for (const double x : p.form_w)
        f.d(x);
    f.i(p.form_resident);
    f.i(static_cast<long long>(p.cwin_op.size()));
    for (int x : p.cwin_op)
        f.i(x);
    for (long x : p.cwin_off)
        f.i(x);
    f.i(static_cast<long long>(p.cform.size()));
    for (const MatvecPlan::CForm& e : p.cform) {
        f.i(e.out_off);
        f.i(e.src_op);
        f.d(e.w);
        f.i(e.transpose);
        f.i(e.rows);
        f.i(e.cols);
        f.i(e.stride);
        f.i(e.woff);
        f.i(e.nm);
    }
    f.i(p.window_doubles);
    return f.h;
}

void plan_fingerprint_report(const MatvecPlan& p, const char* sym) {
    if (!plan_hash_on())
        return;
    static int seq = 0;
    std::fprintf(stderr,
                 "[planhash] r%d %s #%d psi %d g1 %zu g2 %zu red %zu chunks %zu ops %zu form %zu cform %zu "
                 "%s h %016llx\n",
                 compop_mpi().rank,
                 sym,
                 seq++,
                 p.total_psi,
                 p.g1.size(),
                 p.g2.size(),
                 p.red.size(),
                 p.chunks.size(),
                 p.ops.size(),
                 p.form.size(),
                 p.cform.size(),
                 p.form_resident ? "resident" : "rolling",
                 static_cast<unsigned long long>(plan_fingerprint(p)));
}

} // namespace compop
