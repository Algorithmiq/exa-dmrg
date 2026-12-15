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

// The rows of the formed blocks a plan reads (window_formed_rows): a formed block read in a range of
// its rows holds that range, through a stage-1 or a stage-2 entry and in either orientation; one read
// in every row, one read in two shapes (two lds, as the content dedup can merge a block with one of
// another shape) and a block that is not formed stay whole, and a plan without a window keeps op_win
// empty.

#include <cstdio>
#include <string>
#include <vector>

#include "compop/matvec/compiler.hpp"
#include "compop/matvec/plan.hpp"

using namespace compop;

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++g_fail;
        std::printf("FAIL: %s\n", what.c_str());
    }
}

// A plan of n operands of 8 × 3 doubles each, formed where formed[i].
MatvecPlan plan_of(const std::vector<char>& formed) {
    MatvecPlan p;
    for (std::size_t i = 0; i < formed.size(); ++i) {
        OperandHandle h;
        h.size = 24;
        p.ops.push_back(h);
    }
    p.op_formed = formed;
    return p;
}

// A stage-1 entry U = Ψ · op(B), op(B) of k rows of B from b_row on (transB: B's rows are op(B)'s columns).
MatvecPlan::G1 g1(int op, int ld, int b_row, int k, int cols, bool transB) {
    MatvecPlan::G1 e{};
    e.rows = 1;
    e.cols = cols;
    e.k = k;
    e.b_op = op;
    e.b_ld = ld;
    e.transB = transB;
    e.b_row = b_row;
    return e;
}

// A stage-2 entry V = op(A) · U, op(A) of rows rows (transA: A's rows are op(A)'s k).
MatvecPlan::G2 g2(int op, int ld, int a_row, int rows, int k, bool transA) {
    MatvecPlan::G2 e{};
    e.rows = rows;
    e.cols = 1;
    e.k = k;
    e.a_op = op;
    e.a_ld = ld;
    e.transA = transA;
    e.a_row = a_row;
    return e;
}

bool window_is(const MatvecPlan& p, int op, int r0, int rows) {
    const MatvecPlan::OpWin* w = p.window(op);
    return w && w->r0 == r0 && w->rows == rows && w->c0 == 0 && w->cols == 3
           && p.ops[static_cast<std::size_t>(op)].size == static_cast<long>(rows) * 3;
}

} // namespace

int main() {
    {
        // 0: rows [2, 5) through a stage-1 entry; 1: two shapes; 2: every row; 3: not formed;
        // 4: rows [4, 6) through a stage-2 entry; 5: rows [1, 3) through a transposed stage-1 entry
        // (op(B) of 2 columns, B's rows 1 and 2); 6: rows [6, 8) and [0, 1) read, so the range [0, 8)
        MatvecPlan p = plan_of({1, 1, 1, 0, 1, 1, 1});
        p.g1.push_back(g1(0, 3, 2, 3, 3, false));
        p.g1.push_back(g1(1, 3, 0, 2, 3, false));
        p.g2.push_back(g2(1, 4, 0, 2, 3, false));
        p.g1.push_back(g1(2, 3, 0, 8, 3, false));
        p.g1.push_back(g1(3, 3, 1, 1, 3, false));
        p.g2.push_back(g2(4, 3, 4, 2, 3, false));
        p.g1.push_back(g1(5, 3, 1, 3, 2, true));
        p.g1.push_back(g1(6, 3, 6, 2, 3, false));
        p.g1.push_back(g1(6, 3, 0, 1, 3, false));
        const long held = window_formed_rows(p);
        check(window_is(p, 0, 2, 3), "a stage-1 read of rows [2, 5) gives the window [2, 5)");
        check(!p.window(1) && p.ops[1].size == 24, "a block read in two shapes stays whole");
        check(!p.window(2) && p.ops[2].size == 24, "a block read in every row stays whole");
        check(!p.window(3) && p.ops[3].size == 24, "a block that is not formed stays whole");
        check(window_is(p, 4, 4, 2), "a stage-2 read of rows [4, 6) gives the window [4, 6)");
        check(window_is(p, 5, 1, 2), "a transposed stage-1 read of rows [1, 3) gives the window [1, 3)");
        check(!p.window(6) && p.ops[6].size == 24, "reads at both ends span the block");
        check(held == 9 + 24 + 24 + 6 + 6 + 24, "the formed slots hold " + std::to_string(held) + " doubles");
    }
    {
        MatvecPlan p = plan_of({1, 0});
        p.g1.push_back(g1(0, 3, 0, 8, 3, false));
        p.g1.push_back(g1(1, 3, 2, 1, 3, false));
        window_formed_rows(p);
        check(p.op_win.empty(), "a plan without a window keeps op_win empty");
    }
    std::printf("%s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
