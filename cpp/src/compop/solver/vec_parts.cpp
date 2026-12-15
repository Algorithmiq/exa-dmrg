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

// Row slices and window parts of a distributed vector (solver/vec_parts.hpp).
#include "compop/solver/vec_parts.hpp"

#include <algorithm>
#include <vector>

#include "compop/comm/mpi.hpp"
#include "compop/matvec/windows.hpp"

namespace compop {

namespace {

// A run of the packed vector held by one row slice and one part: its peer (the other side's rank),
// its first packed index and length, and its offsets in the slice and in the parts.
struct Seg {
    int peer;
    long x0, len;
    long row_off, part_off;
};

// The runs this rank holds as a part (peer: the slice owner) and as a row slice (peer: the part
// owner), each in packed order.
void segments(const VecWindows& w, long n, std::size_t nl, int r, std::vector<Seg>& as_part, std::vector<Seg>& as_row) {
    const long L = static_cast<long>(nl);
    for (const VecWindows::Win& x : w.win) {
        const long a = x.lo + r * x.part, b = std::min(x.lo + (r + 1) * x.part, x.hi);
        for (long s = a; s < b;) {
            const long owner = s / L, e = std::min(b, (owner + 1) * L);
            as_part.push_back({static_cast<int>(owner), s, e - s, s - owner * L, x.off + (s - a)});
            s = e;
        }
    }
    const long lo = r * L, hi = std::min(n, (r + 1) * L);
    if (lo >= hi)
        return;
    for (int j = w.window_of(lo); j < w.count(); ++j) {
        const VecWindows::Win& x = w.win[static_cast<std::size_t>(j)];
        if (x.lo >= hi)
            break;
        const long a = std::max(lo, x.lo), b = std::min(hi, x.hi);
        if (a >= b || x.part <= 0)
            continue;
        for (long p = (a - x.lo) / x.part; p * x.part + x.lo < b; ++p) {
            const long pa = std::max(a, x.lo + p * x.part), pb = std::min(b, x.lo + (p + 1) * x.part);
            if (pa < pb)
                as_row.push_back({static_cast<int>(p), pa, pb - pa, pa - lo, x.off + (pa - x.lo - p * x.part)});
        }
    }
}

// The all-to-all of one direction: this rank sends the runs of `out` (read at their `from` offsets,
// a columns of stride `from_ld`) and receives those of `in` (written at their `to` offsets).
template <class FromOff, class ToOff>
void exchange(const std::vector<Seg>& out,
              const std::vector<Seg>& in,
              const double* src,
              std::size_t src_ld,
              FromOff from,
              double* dst,
              std::size_t dst_ld,
              ToOff to,
              int a,
              const Comm& comm) {
    const int np = comm.size;
    std::vector<std::size_t> sn(static_cast<std::size_t>(np), 0), rn(static_cast<std::size_t>(np), 0);
    for (const Seg& s : out)
        sn[static_cast<std::size_t>(s.peer)] += static_cast<std::size_t>(s.len) * a;
    for (const Seg& s : in)
        rn[static_cast<std::size_t>(s.peer)] += static_cast<std::size_t>(s.len) * a;
    std::vector<std::size_t> so(static_cast<std::size_t>(np), 0), ro(static_cast<std::size_t>(np), 0);
    for (int p = 1; p < np; ++p) {
        so[static_cast<std::size_t>(p)] = so[static_cast<std::size_t>(p) - 1] + sn[static_cast<std::size_t>(p) - 1];
        ro[static_cast<std::size_t>(p)] = ro[static_cast<std::size_t>(p) - 1] + rn[static_cast<std::size_t>(p) - 1];
    }
    std::vector<double> sb(std::max<std::size_t>(so.back() + sn.back(), 1));
    std::vector<double> rb(std::max<std::size_t>(ro.back() + rn.back(), 1));
    std::vector<std::size_t> at = so;
    for (const Seg& s : out)
        for (int q = 0; q < a; ++q) {
            const double* f = src + static_cast<std::size_t>(q) * src_ld + static_cast<std::size_t>(from(s));
            std::copy(f, f + s.len, sb.begin() + static_cast<std::ptrdiff_t>(at[static_cast<std::size_t>(s.peer)]));
            at[static_cast<std::size_t>(s.peer)] += static_cast<std::size_t>(s.len);
        }
    compop_alltoallv_doubles_large(sb.data(), so, sn, rb.data(), ro, rn, comm);
    at = ro;
    for (const Seg& s : in)
        for (int q = 0; q < a; ++q) {
            const double* f = rb.data() + at[static_cast<std::size_t>(s.peer)];
            std::copy(f, f + s.len, dst + static_cast<std::size_t>(q) * dst_ld + static_cast<std::size_t>(to(s)));
            at[static_cast<std::size_t>(s.peer)] += static_cast<std::size_t>(s.len);
        }
}

} // namespace

void parts_of_whole(const VecWindows& w, const double* whole, int rank, double* parts) {
    std::fill(parts, parts + w.rows, 0.0);
    for (const VecWindows::Win& x : w.win) {
        const long a = x.lo + rank * x.part, b = std::min(x.lo + (rank + 1) * x.part, x.hi);
        if (a < b)
            std::copy(whole + a, whole + b, parts + x.off);
    }
}

void whole_of_parts(const VecWindows& w, const double* all, double* whole) {
    for (int r = 0; r < w.np; ++r)
        for (const VecWindows::Win& x : w.win) {
            const long a = x.lo + r * x.part, b = std::min(x.lo + (r + 1) * x.part, x.hi);
            if (a < b) {
                const double* p = all + static_cast<std::size_t>(r) * static_cast<std::size_t>(w.rows) + x.off;
                std::copy(p, p + (b - a), whole + a);
            }
        }
}

void rows_to_parts(const VecWindows& w,
                   long n,
                   const double* rows,
                   std::size_t nl,
                   double* parts,
                   int a,
                   const Comm& comm) {
    std::vector<Seg> as_part, as_row;
    segments(w, n, nl, comm.rank, as_part, as_row);
    std::fill(parts, parts + static_cast<std::size_t>(w.rows) * a, 0.0);
    exchange(
        as_row,
        as_part,
        rows,
        nl,
        [](const Seg& s) { return s.row_off; },
        parts,
        static_cast<std::size_t>(w.rows),
        [](const Seg& s) { return s.part_off; },
        a,
        comm);
}

void parts_to_rows(const VecWindows& w,
                   long n,
                   const double* parts,
                   double* rows,
                   std::size_t nl,
                   int a,
                   const Comm& comm) {
    std::vector<Seg> as_part, as_row;
    segments(w, n, nl, comm.rank, as_part, as_row);
    std::fill(rows, rows + nl * static_cast<std::size_t>(a), 0.0);
    exchange(
        as_part,
        as_row,
        parts,
        static_cast<std::size_t>(w.rows),
        [](const Seg& s) { return s.part_off; },
        rows,
        nl,
        [](const Seg& s) { return s.row_off; },
        a,
        comm);
}

} // namespace compop
