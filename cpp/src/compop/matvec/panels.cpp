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

// The operator panels of a bond in a compiled plan (matvec/panels.hpp).
#include "compop/matvec/panels.hpp"

#include <array>
#include <cstddef>
#include <vector>

namespace compop {

int take_panels(MatvecPlan& plan, const PanelStore& store) {
    const std::size_t n = plan.ops.size();
    // per operand the ld its entries read it with (−1: read in two shapes, or not as it is) and the
    // entries with the rectangle each reads (r0, r1, c0, c1)
    struct Ref {
        bool g2;
        std::size_t e;
        std::array<int, 4> rect;
    };
    std::vector<int> ld(n, 0);
    std::vector<std::vector<Ref>> refs(n);
    for (std::size_t i = 0; i < n && i < plan.op_formed.size(); ++i)
        if (plan.op_formed[i] != 0)
            ld[i] = -1;
    for (const MatvecPlan::Form& f : plan.form)
        ld[static_cast<std::size_t>(f.src_op)] = -1;
    for (const MatvecPlan::CForm& f : plan.cform)
        ld[static_cast<std::size_t>(f.src_op)] = -1;
    auto read = [&](int op, int bld, const Ref& r) {
        int& l = ld[static_cast<std::size_t>(op)];
        l = l == 0 || l == bld ? bld : -1;
        refs[static_cast<std::size_t>(op)].push_back(r);
    };
    for (std::size_t q = 0; q < plan.g1.size(); ++q) { // op(B): k × cols, or rows × k (op_left)
        const MatvecPlan::G1& e = plan.g1[q];
        const int m = e.op_left ? e.rows : e.cols;
        if (e.transB != e.op_left)
            read(e.b_op, e.b_ld, {false, q, {e.b_row, e.b_row + m, e.b_col, e.b_col + e.k}});
        else
            read(e.b_op, e.b_ld, {false, q, {e.b_row, e.b_row + e.k, e.b_col, e.b_col + m}});
    }
    for (std::size_t q = 0; q < plan.g2.size(); ++q) { // op(A): rows × k, or k × cols (op_right)
        const MatvecPlan::G2& e = plan.g2[q];
        const int m = e.op_right ? e.cols : e.rows;
        if (e.transA != e.op_right)
            read(e.a_op, e.a_ld, {true, q, {e.a_row, e.a_row + e.k, e.a_col, e.a_col + m}});
        else
            read(e.a_op, e.a_ld, {true, q, {e.a_row, e.a_row + m, e.a_col, e.a_col + e.k}});
    }
    auto inside = [](const std::array<int, 4>& r, const MatvecPlan::OpWin& w) {
        return w.rows > 0 && r[0] >= w.r0 && r[1] <= w.r0 + w.rows && r[2] >= w.c0 && r[3] <= w.c0 + w.cols;
    };
    int taken = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (ld[i] <= 0 || !plan.ops[i].id.named() || plan.ops[i].off != 0)
            continue;
        const PanelLoc loc = store.find(plan.ops[i].id);
        // a host panel serves the host executors and the upload, which read row after row
        const bool host = loc.host != nullptr && !loc.transposed;
        if (!host && loc.dev == nullptr)
            continue;
        bool fits = true, first = false, second = false;
        for (const Ref& r : refs[i]) {
            if (inside(r.rect, loc.win))
                first = true;
            else if (inside(r.rect, loc.win2))
                second = true;
            else
                fits = false;
        }
        if (!fits)
            continue;
        const OperandHandle whole = plan.ops[i];
        plan.op_win.resize(plan.ops.size());
        if (!first) { // every read in the second window: the operand takes it
            plan.op_win[i] = loc.win2;
            plan.ops[i].off = loc.off2;
            plan.ops[i].size = static_cast<long>(loc.win2.rows) * loc.win2.cols;
            if (host) {
                plan.ops[i].host = loc.host + loc.off2;
                plan.ops[i].stub = false;
            }
            ++taken;
            continue;
        }
        plan.op_win[i] = loc.win;
        plan.ops[i].size = static_cast<long>(loc.win.rows) * loc.win.cols;
        if (host) {
            plan.ops[i].host = loc.host;
            plan.ops[i].stub = false;
        }
        ++taken;
        if (!second)
            continue;
        // the reads of the second window on a copy of the operand, off2 further into the slot
        const int j = static_cast<int>(plan.ops.size());
        OperandHandle h = whole;
        h.off = loc.off2;
        h.size = static_cast<long>(loc.win2.rows) * loc.win2.cols;
        if (host) {
            h.host = loc.host + loc.off2;
            h.stub = false;
        }
        plan.ops.push_back(h);
        if (plan.op_formed.size() + 1 == plan.ops.size())
            plan.op_formed.push_back(0);
        if (plan.op_tag.size() + 1 == plan.ops.size()) {
            const std::array<signed char, 3> tag = plan.op_tag[i];
            plan.op_tag.push_back(tag);
        }
        plan.op_win.push_back(loc.win2);
        for (const Ref& r : refs[i])
            if (!inside(r.rect, loc.win)) {
                if (r.g2)
                    plan.g2[r.e].a_op = j;
                else
                    plan.g1[r.e].b_op = j;
            }
        ++taken;
    }
    return taken;
}

} // namespace compop
