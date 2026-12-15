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

#include <array>
#include <cstddef>
#include <vector>

#include "compop/matvec/executor.hpp"
#include "compop/matvec/plan.hpp"

// The fine forming of the matvec's formed blocks (Config::cd_fine). Under the matvec by row boxes a rank of panel j
// applies the rows J_j of its slot's formed blocks; each is a sum over every cre of the complementary block, so
// forming them where they are applied needs the rows and columns J_j of every source (2/c_J of them) on every rank of
// the panel. Here the columns of panel j split its rows into their parts (Distribution::fine_cut): every rank forms
// its part of the rows of every formed block that a rank of its grid row reads, from the stream's windows of that
// part (2/P_c of the sources), and an exchange inside the row brings every rank the rows of its own blocks.

namespace compop {

class Distribution;
struct CdSlice;
struct CompH;
struct Config;

// Whether the bond's matvec forms by the fine cut: cd_fine with dotext_cells, U(1), above one rank, the bond by row
// boxes (a box on) and its cre/des streamed with the gather. The same on every rank.
bool fine_forming(const Config& cfg, const Distribution& dist);

// The row forms of a bond (MatvecPlan::row_forms): the blocks of the complementary P and Q of the bond's grid row that
// the matvec forms from sources in the streamed cre/des, in the order of their keys, factors and blocks, which every
// rank of the row shares. Needs the stream's layout (compop_cd_prepare).
std::vector<MatvecPlan::RowForm> row_forms_of(const CompH& h);

// The doubles of this rank's part of the rows of the row forms (a bound of what RowForming holds: a block that no
// rank reads in this rank's part counts too).
std::size_t fine_forming_doubles(const std::vector<MatvecPlan::RowForm>& forms, const Distribution& dist);

// The fine forming of one bond. Its constructor and regroup() are collective in the grid row; every rank of the row
// builds one when fine_forming() holds and its executor exists on every rank.
class RowForming {
public:
    // own: the executor's formed blocks whose sources stream in (GpuExecutor::take_stream_forming), every one of them
    // among the plan's row forms. Exchanges the rows every rank of the row reads and sets up this rank's forming.
    RowForming(const MatvecPlan& plan, std::vector<StreamFormed> own, const Distribution& dist);
    ~RowForming();
    RowForming(const RowForming&) = delete;
    RowForming& operator=(const RowForming&) = delete;

    // The cre-prefix offsets of the slots this rank's forming reads (ascending, distinct).
    std::vector<std::size_t> reads() const;
    // Adds the slice's contributions to this rank's rows.
    void slice(const CdSlice& s);
    // Brings every rank of the row the rows of its formed blocks from the ranks that formed them, added onto the
    // executor's slots, in rounds of at most `budget` doubles sent and received per rank (a block more than the
    // budget goes alone). Releases this rank's rows.
    void regroup(std::size_t budget);

private:
    // A rank's read of a row form: the form, the rows [r0, r1) of its block.
    struct Need {
        int key, r0, r1;
    };
    const MatvecPlan& plan_;
    const Distribution& dist_;
    std::vector<StreamFormed> own_;                     // this rank's reads, in the order of needs_[me_]
    int cols_ = 1, me_ = 0;                             // the row's ranks (by column) and this rank's place
    std::vector<std::vector<Need>> needs_;              // per column of the row, its reads
    std::vector<std::vector<std::array<int, 2>>> fine_; // per row form and column, its part of the block's rows
    std::vector<std::array<int, 2>> mine_;              // per row form, the rows this rank forms
    std::vector<std::size_t> at_;                       // per row form, the offset of its rows in this rank's buffer
    double* rows_ = nullptr;                            // this rank's rows of the row forms
    std::vector<SliceForm> forms_;                      // the contributions to them
};

} // namespace compop
