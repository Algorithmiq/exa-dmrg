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

#pragma once

#include <vector>

// What a matvec plan reads of the two-site vector and writes of σ.

namespace compop {

struct MatvecPlan;

// The parts of the packed two-site vector a plan touches: per block of its layout the rectangle that
// bounds what its chains read of Ψ and the one that bounds what they write of σ, and the doubles of
// the exact unions.
struct PlanReach {
    // Rows [r0, r1) and columns [c0, c1) of a block.
    struct Rect {
        int r0 = 0, r1 = 0, c0 = 0, c1 = 0;
        bool empty() const { return r1 <= r0 || c1 <= c0; }
        long size() const { return empty() ? 0 : static_cast<long>(r1 - r0) * (c1 - c0); }
        // The smallest rectangle holding this one and o.
        void add(const Rect& o);
    };
    // Per block of the layout, in its order.
    std::vector<Rect> in, out;
    // The doubles of the rectangles, and of the unions of the reads and of the writes.
    long in_box = 0, out_box = 0;
    long in_exact = 0, out_exact = 0;
};

// The reads and writes of plan p (its g1, g2 and reduction entries; before release_build_arrays);
// the exact unions only with `exact` (else they are the rectangles).
PlanReach plan_reach(const MatvecPlan& p, bool exact = true);

// A plan in reach form (Config::mv_reach): its Ψ and σ offsets address compact buffers that hold
// only what this rank's chains read and write, the rectangles of PlanReach block after block in
// packed order, each row-major at the width of its rectangle. A segment is a run of doubles that is
// contiguous in both: its packed offset, its length and its compact offset, in packed order (so the
// segments in one rank's part of the vector are consecutive in the compact buffer too).
struct VecReach {
    bool on = false;
    std::vector<long> in_off, in_len, in_pos;
    std::vector<long> out_off, out_len, out_pos;
    long in_n = 0, out_n = 0;
};

// Turns a plan of one window covering the vector (plan_vec_windows with one window) into its reach
// form: the segments, the entries' Ψ offsets and strides into the compact input, the reduction
// entries into the compact output, and the window's input and σ buffers at their compact lengths.
void make_reach_plan(MatvecPlan& p);

} // namespace compop
