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

// Dist2D: the ranks of a run as a grid of rows × columns, its row and column communicators, and the
// collectives on the axes of a distribution.
#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

#include "compop/comm/device_coll.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/dist/distribution.hpp"

namespace compop {

namespace {

[[noreturn]] void stop(const std::string& why) {
    throw std::runtime_error("[compop] 2D distribution: " + why);
}

// The columns: the given count, or the ranks per host when every host holds the same number.
int resolve_cols(const Comm& comm, int cols) {
    if (cols < 0)
        stop("dist2d_cols = " + std::to_string(cols) + "; the columns are a count, 0 for the ranks per host");
    if (cols > 0)
        return cols;
    int lo = compop_node_local_size(comm), hi = lo;
    compop_allreduce_min(lo, comm);
    compop_allreduce_max(hi, comm);
    if (lo != hi)
        stop("dist2d_cols = 0 takes the ranks per host, but the hosts hold " + std::to_string(lo) + " to "
             + std::to_string(hi) + " ranks; set dist2d_cols");
    return lo;
}

// Whether every row of g lies inside one host. Rank-uniform: the node leaders are the same table on
// every rank.
bool rows_in_hosts(const Comm& comm, const Grid& g) {
    for (int r = 0; r < comm.size; ++r)
        if (compop_node_leader(r, comm) != compop_node_leader(g.at(g.row_of(r), 0), comm))
            return false;
    return true;
}

// The row and column communicators of a grid, by the run's communicator and the column count: split
// once per process, so a session's runs reuse them.
struct Axes {
    const Comm* row = nullptr;
    const Comm* col = nullptr;
};
std::map<std::pair<long, int>, Axes> g_axes;

} // namespace

Dist2D::Dist2D(const SymmetryRules& rules, const Comm& comm, int cols, bool cells, int ranges, bool comps_columns)
    : Dist1D(rules, comm),
      cells_(cells),
      comps_columns_(comps_columns) {
    cell_ranges_ = ranges;
    const int c = resolve_cols(comm, cols);
    if (comm.size % c != 0)
        stop("np = " + std::to_string(comm.size) + " is not a multiple of the " + std::to_string(c)
             + " columns (dist2d_cols)");
    grid_ = {comm.size / c, c};
    row_in_host_ = rows_in_hosts(comm, grid_);
    // An axis of one rank is this process alone, an axis of every rank the run's communicator; the
    // others are split from it.
    const int row = grid_.row_of(comm.rank), col = grid_.col_of(comm.rank);
    Axes& ax = g_axes[{comm.handle, c}];
    if (!ax.row) {
        const Comm& self = compop_mpi_self();
        ax.row = grid_.cols == 1 ? &self : grid_.rows == 1 ? &comm : &comm.split(row, col);
        ax.col = grid_.rows == 1 ? &self : grid_.cols == 1 ? &comm : &comm.split(col, row);
    }
    row_ = ax.row;
    col_ = ax.col;
    if (!splits_axes())
        return;
    // A split axis holds the ranks of its row or column, in their order: each sums the run's ranks
    // of the axis.
    double row_sum = comm.rank, col_sum = comm.rank, row_want = 0.0, col_want = 0.0;
    compop_allreduce_sum(&row_sum, 1, *row_);
    compop_allreduce_sum(&col_sum, 1, *col_);
    for (int k = 0; k < grid_.cols; ++k)
        row_want += grid_.at(row, k);
    for (int k = 0; k < grid_.rows; ++k)
        col_want += grid_.at(k, col);
    int ok = row_->size == grid_.cols && col_->size == grid_.rows && row_->rank == col && col_->rank == row
                     && row_sum == row_want && col_sum == col_want
                 ? 1
                 : 0;
    compop_allreduce_min(ok, comm);
    if (!ok)
        stop("the row and column communicators do not hold the ranks of the grid's rows and columns");
}

void Dist2D::install(int n_orb, double s_weight) {
    if (!cells_) {
        Dist1D::install(n_orb, s_weight);
        return;
    }
    const PairLine line = pair_line(n_orb);
    sites_per_orbital_ = line.sites_per_orbital;
    key_row_ = compop_owner_map(line, s_weight, grid_.rows, comm_);
    const std::size_t n = static_cast<std::size_t>(line.n_sites) * (line.n_sites + 1) / 2;
    if (key_row_.empty())
        key_row_.assign(n, 0);
    pair_owner_.assign(n, 0);
    std::vector<int> next(static_cast<std::size_t>(grid_.rows), 0);
    for (std::size_t p = 0; p < n; ++p) {
        const int row = key_row_[p];
        pair_owner_[p] = grid_.at(row, next[static_cast<std::size_t>(row)]++ % grid_.cols);
    }
}

int Dist2D::key_row(int mi, int mj) const {
    if (!cells_)
        return Distribution::key_row(mi, mj);
    return key_row_[static_cast<std::size_t>(compop_pair_index(mi, mj))];
}

const Comm& Dist2D::axis_comm(Axis a) const {
    switch (a) {
        case Axis::Row:
            return *row_;
        case Axis::Col:
            return *col_;
        case Axis::All:
            break;
    }
    return comm_;
}

void Dist2D::open_device_axes() {
    if (!splits_axes() || !compop_nccl_available(comm_))
        return;
    int have = compop_nccl_available(*row_) && compop_nccl_available(*col_) ? 1 : 0;
    compop_allreduce_min(have, comm_);
    // Split by an earlier run on this communicator and these columns.
    if (have)
        return;
    compop_nccl_finalize(*row_);
    compop_nccl_finalize(*col_);
    const int row = grid_.row_of(rank()), col = grid_.col_of(rank());
    const bool row_up = compop_nccl_split(comm_, *row_, row, col);
    const bool col_up = compop_nccl_split(comm_, *col_, col, row);
    int ok = row_up && col_up ? 1 : 0;
    compop_allreduce_min(ok, comm_);
    if (ok)
        return;
    // With shared resources the axes and comm's are one family: all of it goes, and the next run
    // starts comm's again.
    compop_nccl_finalize(comm_);
    stop("the device communicators of the grid's rows and columns did not come up on every rank "
         "(NCCL_DEBUG=INFO to diagnose; COMPOP_DEVICE_MPI=0 runs every device collective on MPI)");
}

std::string Dist2D::describe() const {
    std::string s = std::to_string(grid_.rows) + " x " + std::to_string(grid_.cols) + " grid (rows x columns)";
    if (!row_in_host_)
        s += ", rows across hosts (their exchanges on host-staged MPI)";
    if (!splits_axes())
        return s + ", its axes the run's communicator and single ranks";
    if (compop_nccl_available(*row_))
        return s + ", axis device collectives on NCCL split from the run's ("
               + (compop_nccl_shares(*row_) ? "its resources shared)" : "own resources)");
    return s + ", axis device collectives on " + (compop_mpi_gpu_aware() ? "CUDA-aware MPI" : "host-staged MPI");
}

void Distribution::row_exchange(const double* d_send,
                                const std::vector<std::size_t>& send_off,
                                const std::vector<std::size_t>& send_n,
                                double* d_recv,
                                const std::vector<std::size_t>& recv_off,
                                const std::vector<std::size_t>& recv_n) const {
    if (row_in_host())
        gpu_alltoallv_region(d_send, send_off, send_n, d_recv, recv_off, recv_n, axis_comm(Axis::Row));
    else
        gpu_alltoallv_region_mpi(d_send, send_off, send_n, d_recv, recv_off, recv_n, axis_comm(Axis::Row));
}

int Distribution::col_slab_begin(const double* d_slab, double* d_piece, std::size_t n_piece) const {
    return gpu_reduce_scatter_region_begin(d_slab, d_piece, n_piece, axis_comm(Axis::Col));
}

void Distribution::col_slab_end(int ticket) const {
    gpu_allreduce_region_end(ticket);
}

void Distribution::col_chunks_to_rows(const std::vector<long>& roff,
                                      long chunk,
                                      const double* d_chunk,
                                      double* d_piece) const {
    // Over MPI, not NCCL point-to-point: the parts cross hosts. The chunk is the column
    // completion's output, so the copies run on the collective lane beside the next slab's forming.
    const Comm& col = axis_comm(Axis::Col);
    const int rows = col.size;
    // The column's ranks are ranked by row.
    const int me = col.rank;
    const std::size_t nr = static_cast<std::size_t>(rows);
    std::vector<std::size_t> so(nr, 0), sn(nr, 0), ro(nr, 0), rn(nr, 0);
    const long c0 = me * chunk, c1 = c0 + chunk;
    const long p0 = roff[static_cast<std::size_t>(me)], p1 = roff[static_cast<std::size_t>(me) + 1];
    for (int r = 0; r < rows; ++r) {
        const std::size_t i = static_cast<std::size_t>(r);
        // my chunk's part of row r's piece
        const long s0 = std::max(c0, roff[i]), s1 = std::min(c1, roff[i + 1]);
        if (s1 > s0) {
            so[i] = static_cast<std::size_t>(s0 - c0);
            sn[i] = static_cast<std::size_t>(s1 - s0);
        }
        // the part of my row's piece that row r's chunk holds
        const long r0 = std::max(r * chunk, p0), r1 = std::min((r + 1) * chunk, p1);
        if (r1 > r0) {
            ro[i] = static_cast<std::size_t>(r0 - p0);
            rn[i] = static_cast<std::size_t>(r1 - r0);
        }
    }
    gpu_alltoallv_region_mpi(d_chunk, so, sn, d_piece, ro, rn, col, /*on_lane=*/true);
}

std::vector<std::vector<RowRange>> sector_cut(const std::vector<int>& rows,
                                              const std::vector<double>& cost,
                                              int cols,
                                              bool whole_sectors) {
    const int nsec = static_cast<int>(rows.size());
    // positions are rows counted over the sectors in order; start[s] the first row of sector s
    std::vector<long> start(static_cast<std::size_t>(nsec) + 1, 0);
    std::vector<double> cum(static_cast<std::size_t>(nsec) + 1, 0.0);
    for (int s = 0; s < nsec; ++s) {
        const double c = cost[s] > 0.0 ? cost[s] : 0.0;
        start[s + 1] = start[s] + rows[s];
        cum[s + 1] = cum[s] + c * rows[s];
    }
    const double total = cum[nsec];
    const double target = cols > 0 ? total / cols : total;
    std::vector<long> pos(static_cast<std::size_t>(cols) + 1, 0);
    pos[cols] = start[nsec];
    for (int g = 1; g < cols; ++g) {
        const double t = target * g;
        int s = 0;
        while (s < nsec - 1 && cum[s + 1] <= t)
            ++s;
        const double sc = cost[s] > 0.0 ? cost[s] : 0.0;
        long at;
        // A large sector: cut inside it.
        if (!whole_sectors && sc * rows[s] > target)
            at = start[s] + std::min<long>(rows[s], std::max<long>(0, std::lround((t - cum[s]) / sc)));
        else
            at = t - cum[s] < cum[s + 1] - t ? start[s] : start[s + 1];
        pos[g] = std::max(at, pos[g - 1]);
    }
    std::vector<std::vector<RowRange>> cut(static_cast<std::size_t>(cols));
    for (int g = 0; g < cols; ++g)
        for (int s = 0; s < nsec; ++s) {
            if (!(cost[s] > 0.0) || rows[s] <= 0)
                continue;
            const long lo = std::max(pos[g], start[s]), hi = std::min(pos[g + 1], start[s + 1]);
            if (hi > lo)
                cut[g].push_back({s, static_cast<int>(lo - start[s]), static_cast<int>(hi - start[s])});
        }
    return cut;
}

CellCut cell_cut(const std::vector<int>& rows, const std::vector<double>& weight, int cols, int ranges) {
    const std::size_t n = rows.size();
    cols = std::max(cols, 1);
    double total = 0.0;
    // The sectors of rows and weight; a sector of rows without a finite positive weight is placed
    // after them.
    const auto weighs = [&](std::size_t s) { return std::isfinite(weight[s]) && weight[s] > 0.0; };
    std::vector<std::size_t> work;
    for (std::size_t s = 0; s < n; ++s)
        if (rows[s] > 0 && weighs(s)) {
            total += weight[s] * rows[s];
            work.push_back(s);
        }
    const double share = total / cols;
    // A piece: `rows` rows of sector s in column col.
    struct Piece {
        std::size_t s;
        int rows;
        double cost;
        int col = 0;
    };
    // The pieces, the costliest first, each onto the column of the least cost so far; the heaviest
    // column's cost.
    auto place = [&](std::vector<Piece>& pc) {
        std::stable_sort(pc.begin(), pc.end(), [](const Piece& a, const Piece& b) { return a.cost > b.cost; });
        std::vector<double> load(static_cast<std::size_t>(cols), 0.0);
        for (Piece& p : pc) {
            p.col = static_cast<int>(std::min_element(load.begin(), load.end()) - load.begin());
            load[static_cast<std::size_t>(p.col)] += p.cost;
        }
        return *std::max_element(load.begin(), load.end());
    };
    std::vector<Piece> pc;
    for (const std::size_t s : work) {
        const double w = weight[s];
        // Every sector in `cols` equal pieces.
        if (ranges == 2 && rows[s] >= cols) {
            for (int j = 0; j < cols; ++j) {
                const int r = static_cast<int>(static_cast<long>(rows[s]) * (j + 1) / cols
                                               - static_cast<long>(rows[s]) * j / cols);
                pc.push_back({s, r, w * r});
            }
            continue;
        }
        // A sector costlier than the share: pieces of the share and a rest.
        int each = rows[s], count = 1;
        if (ranges == 1 && w * rows[s] > share) {
            each = static_cast<int>(std::max(1.0, std::floor(share / w)));
            count = rows[s] / each;
        }
        for (int j = 0; j < count; ++j)
            pc.push_back({s, each, w * each});
        if (const int rest = rows[s] - count * each; rest > 0)
            pc.push_back({s, rest, w * rest});
    }
    const double lmax = place(pc);
    if (ranges == 1 && lmax > 1.02 * share) {
        // The pieces again the costliest first, each onto the column with the most room under the
        // share; a piece larger than that room (by more than half a row and 1 % of the share) fills
        // it and its rest goes back into the order.
        std::vector<Piece> todo = pc, line;
        std::vector<double> load(static_cast<std::size_t>(cols), 0.0);
        for (std::size_t i = 0; i < todo.size(); ++i) {
            Piece p = todo[i];
            const int c = static_cast<int>(std::min_element(load.begin(), load.end()) - load.begin());
            const double room = share - load[static_cast<std::size_t>(c)];
            const double w = weight[p.s];
            const int q = static_cast<int>(std::lround(room / w));
            if (p.cost > room + std::max(0.5 * w, 0.01 * share) && q >= 1 && q < p.rows) {
                Piece rest{p.s, p.rows - q, w * (p.rows - q)};
                p.rows = q;
                p.cost = w * q;
                const auto at = std::upper_bound(todo.begin() + static_cast<std::ptrdiff_t>(i) + 1,
                                                 todo.end(),
                                                 rest,
                                                 [](const Piece& a, const Piece& b) { return a.cost > b.cost; });
                todo.insert(at, rest);
            }
            p.col = c;
            load[static_cast<std::size_t>(c)] += p.cost;
            line.push_back(p);
        }
        if (*std::max_element(load.begin(), load.end()) < lmax)
            pc = std::move(line);
    }
    // The weights only balance the columns: the cells terms apply the rows of the cut alone, so every
    // sector of rows is in it. A sector without weight goes whole to the column of the least cost.
    {
        std::vector<double> load(static_cast<std::size_t>(cols), 0.0);
        for (const Piece& p : pc)
            load[static_cast<std::size_t>(p.col)] += p.cost;
        for (std::size_t s = 0; s < n; ++s)
            if (rows[s] > 0 && !weighs(s))
                pc.push_back(
                    {s, rows[s], 0.0, static_cast<int>(std::min_element(load.begin(), load.end()) - load.begin())});
    }
    // per sector the rows of every column, laid out in column order
    std::vector<std::vector<int>> per(n);
    for (const Piece& p : pc) {
        if (per[p.s].empty())
            per[p.s].assign(static_cast<std::size_t>(cols), 0);
        per[p.s][static_cast<std::size_t>(p.col)] += p.rows;
    }
    CellCut cut(static_cast<std::size_t>(cols));
    for (std::size_t s = 0; s < n; ++s) {
        int at = 0;
        for (int col = 0; col < static_cast<int>(per[s].size()); ++col) {
            const int r = per[s][static_cast<std::size_t>(col)];
            if (r > 0)
                cut[static_cast<std::size_t>(col)].push_back({static_cast<int>(s), at, at + r});
            at += r;
        }
    }
    return cut;
}

CellCut Distribution::cell_cut(const std::vector<int>& rows) const {
    // the bond's box, whose slots, K panels and J panels its terms take
    const BoxShape& box = box_shape();
    if (!box.on())
        return cell_cut(rows, grid().cols);
    // every column the panel of its j
    const CellCut panels = cell_cut(rows, box.j);
    CellCut cut(static_cast<std::size_t>(grid().cols));
    for (int c = 0; c < grid().cols; ++c)
        cut[static_cast<std::size_t>(c)] = panels[static_cast<std::size_t>(box.j_of(c))];
    return cut;
}

CellCut Distribution::fine_cut(const std::vector<int>& rows) const {
    const BoxShape& box = box_shape();
    CellCut cut = cell_cut(rows);
    if (!box.on())
        return cut;
    const long parts = static_cast<long>(box.k) * box.p * box.h;
    for (int c = 0; c < static_cast<int>(cut.size()); ++c) {
        const long m = (static_cast<long>(box.h_of(c)) * box.k + box.k_of(c)) * box.p + box.slot_of(c);
        std::vector<RowRange> mine;
        for (const RowRange& r : cut[static_cast<std::size_t>(c)]) {
            const long len = r.hi - r.lo;
            const int lo = r.lo + static_cast<int>(len * m / parts),
                      hi = r.lo + static_cast<int>(len * (m + 1) / parts);
            if (hi > lo)
                mine.push_back({r.sector, lo, hi});
        }
        cut[static_cast<std::size_t>(c)] = std::move(mine);
    }
    return cut;
}

void Distribution::set_bond_pair_rows(const std::vector<std::vector<long long>>& rows) const {
    bond_pair_slots_ = deal_pair_slots(rows, box_shape().p);
}

int Distribution::bond_pair_slot(int mi, int mj) const {
    const long long key = compop_pair_index(mi, mj);
    const auto it = bond_pair_slots_.find(key);
    if (it != bond_pair_slots_.end())
        return it->second;
    return static_cast<int>(key % std::max(box_shape().p, 1));
}

void Distribution::set_box_shape(int k, int j, bool adj) {
    const int cols = grid().cols;
    if (k < 1 || j < 0)
        throw std::runtime_error("[compop] mv_box_k = " + std::to_string(k) + ", mv_box_j = " + std::to_string(j)
                                 + ": the panels are counts (mv_box_j 0: the columns over mv_box_k)");
    if (j == 0)
        j = cols / k;
    if (j < 1 || cols % (k * j) != 0)
        throw std::runtime_error("[compop] row boxes " + std::to_string(k) + " x " + std::to_string(j)
                                 + " do not divide the " + std::to_string(cols) + " columns of the grid");
    box_ = make_box(k, j, cols, adj);
    bond_box_set_ = false;
}

CellCut Distribution::cell_cut(const std::vector<int>& rows, int cols) const {
    if (rows == cell_rows_)
        return compop::cell_cut(rows, cell_weight_, cols, cell_ranges_);
    return compop::cell_cut(rows, std::vector<double>(rows.size(), 1.0), cols, cell_ranges_);
}

void Distribution::set_cell_weights(std::vector<int> rows, std::vector<double> weight) const {
    cell_rows_ = std::move(rows);
    cell_weight_ = std::move(weight);
}

void Distribution::axis_sum_host(Axis a, double* v, std::size_t n) const {
    compop_allreduce_sum(v, n, axis_comm(a));
}

void Distribution::axis_sum_device(Axis a, double* d_v, std::size_t n) const {
    gpu_allreduce_region(d_v, n, axis_comm(a));
}

void Distribution::axis_allgather_host(Axis a, const double* slice, double* full, std::size_t n_loc) const {
    compop_allgather_doubles(slice, full, n_loc, axis_comm(a));
}

void Distribution::axis_allgather_device(Axis a, const double* d_slice, double* d_full, std::size_t n_loc) const {
    gpu_allgather_region(d_slice, d_full, n_loc, axis_comm(a));
}

} // namespace compop
