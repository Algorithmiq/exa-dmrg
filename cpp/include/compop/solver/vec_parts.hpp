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

// Host moves of a distributed vector between the row slices of the Davidson and the parts of the
// windows of a windowed matvec (VecWindows): the slice of rank r is [r · nl, (r + 1) · nl) of the
// packed length n (padded with zeros to np · nl), its parts are part r of every window, window after
// window (w.rows doubles, zero past each window's end).

namespace compop {

struct Comm;
struct VecWindows;

// This rank's parts of a whole vector of length n.
void parts_of_whole(const VecWindows& w, const double* whole, int rank, double* parts);
// The whole vector (the n doubles of the windows) from every rank's parts, np · w.rows doubles rank
// after rank (an all-gather of the parts).
void whole_of_parts(const VecWindows& w, const double* all, double* whole);
// a columns from the row slices (column q at rows + q · nl) into the parts (column q at
// parts + q · w.rows), and back (the slices' padding zero). One all-to-all over comm. Collective.
void rows_to_parts(const VecWindows& w,
                   long n,
                   const double* rows,
                   std::size_t nl,
                   double* parts,
                   int a,
                   const Comm& comm);
void parts_to_rows(const VecWindows& w,
                   long n,
                   const double* parts,
                   double* rows,
                   std::size_t nl,
                   int a,
                   const Comm& comm);

} // namespace compop
