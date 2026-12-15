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

#include <cstddef>
#include <cstdint>
#include <vector>

#include "compop/core/quantum_number.hpp"

// The windows of the windowed matvec (Config::mv_windows).

namespace compop {

struct Config;
struct PsiLayout;
struct SecRange;

// The packed U(1) layout in q-group order cut into output windows: contiguous runs of whole
// q-groups. An apply runs the windows in order; window k reads the input windows of its input set
// (the groups its chains read lie in them) and writes its own σ range only.
//
// Above one rank the windows also distribute the vectors of the solve: window j is cut into np
// parts of `part` doubles, part r held by rank r, every rank holding its part of each window, window
// after window (its rows). The all-gather of window j's parts is window j in packed order (with
// np · part − (hi − lo) zeros at its end), and the reduce-scatter of a σ window buffer of
// np · part doubles leaves each rank its part.
//
// The input buffer holds every input window in a fixed slot, and the output buffer every window's σ
// at a fixed place. By default (decoupled) no two windows share a slot or a σ place: an apply
// gathers all input windows at its start, in the order of their first reader, and reduces each σ
// window behind its compute, so a rank waits for the others only once per apply. The lean pipeline
// reuses memory: window j is gathered during the step before its first reader and kept until its
// last reader ran (live steps [first − 1, last]; windows whose live steps meet never share memory),
// and the σ windows alternate between two buffers, so a rank waits each step for the reduction of
// the window two steps back on every rank.
struct VecWindows {
    struct Win {
        long lo = 0, hi = 0;       // the packed range
        int g_lo = 0, g_hi = 0;    // its q-groups
        int b_lo = 0, b_hi = 0;    // its blocks
        long part = 0;             // the doubles of one part
        long off = 0;              // its part in a rank's rows
        int first = -1, last = -1; // the first and the last window reading it (-1: none)
        long pos = -1;             // its slot in the input buffer (one column; -1: not read)
        long spos = 0;             // its σ in the output buffer (one column)
    };
    std::vector<Win> win;
    // The input windows of window k: in[in_lo[k], in_lo[k + 1]), ascending.
    std::vector<int> in, in_lo;
    int np = 1;
    // The lean pipeline (memory reused between windows).
    bool lean = false;
    // The rows of a rank (Σ part), the input buffer, the longest σ window (np · part) and the output
    // buffer, per column.
    long rows = 0, in_doubles = 0, sig_doubles = 0, sig_len = 0;

    bool empty() const { return win.empty(); }
    int count() const { return static_cast<int>(win.size()); }
    // The doubles of window j's gathered slot (np · part).
    long slot(int j) const { return static_cast<long>(np) * win[static_cast<std::size_t>(j)].part; }
    // The window of packed offset x (the last one for x past the end).
    int window_of(long x) const;
    // Whether window k reads window j.
    bool reads(int k, int j) const;
    // A hash of the windows (ranges, parts and slots), equal on every rank that planned the same.
    std::uint64_t hash() const;
};

// The q-group shifts of the chains of a two-body U(1) Hamiltonian: the change (ΔN, Δ2Sz) of the left
// half (the left block and the first site) under one term. The left and the right factor of a term
// change their halves oppositely, and the factor of fewer operators has at most two, so
// |ΔN| ≤ 2 and |Δ2Sz| ≤ 2, of equal parity: 13 shifts.
std::vector<SZ> u1_group_shifts();

// The windows of L (a U(1) layout in q-group order) over np ranks: the groups in order, a window
// closed before it would pass max_doubles (a longer group is a window of its own); the input set of
// a window: the windows holding a group q − δ for a group q of it and a shift δ. Decoupled: the
// input slots and the σ places one after the other; lean: the input slots by first fit over the
// live steps (the windows taken by their first reader) and two σ buffers. The same on every rank.
VecWindows plan_vec_windows(const PsiLayout& L,
                            const std::vector<SZ>& shifts,
                            long max_doubles,
                            int np,
                            bool lean = false);

// The output window length of Config::mv_window_doubles for a vector of `total` doubles.
long vec_window_doubles(long cfg_doubles, long total);

// Whether the matvec of a run runs in windows (Config::mv_windows): above one rank (at one rank too
// with mv_windows = 2), in U(1) with the q-group order and the device Davidson.
bool vec_windows_on(const Config& cfg, bool spin_adapted, int np);
// The windows of a U(1) bond from its block sectors (the forecast's), as the device plan makes them.
VecWindows vec_windows_of(const SZ& target,
                          const std::vector<SecRange>& Ls,
                          const std::vector<SecRange>& Rs,
                          const Config& cfg,
                          int np);

} // namespace compop
