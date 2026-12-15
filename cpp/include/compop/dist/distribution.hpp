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

// How the engine spreads work and data over the ranks: the owner maps (which rank holds, forms or
// applies what) and the completions (how rank partials become complete results). Every rank holds
// the same Distribution and calls its collectives in the same order; every answer is rank-uniform
// except where it names this rank's own share.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "compop/core/operand_id.hpp"

namespace compop {

struct PairLine;

struct BlockSparseOp;
struct Comm;
struct Config;
struct SymmetryRules;

// Rows per rank when a vector of length n is split into np equal slices: the length is padded up
// to a multiple of np. n itself at one rank.
inline std::size_t row_slice_len(long n, int np) {
    return np <= 1 ? static_cast<std::size_t>(n)
                   : (static_cast<std::size_t>(n) + np - 1) / static_cast<std::size_t>(np);
}

// One part of a matvec comp-S key: the rank that downloads and applies it and the row sectors
// [lo, hi) of the key's operator on its block basis, over all of the key's factors.
struct SPart {
    int rank = 0;
    int lo = 0, hi = 0;
};

// The structural input of a bond's S split: per comp-S key (i, s) the GEMM flops of its coupling
// terms by row sector of its operator, and per rank the GEMM flops of its other matvec terms.
struct SCost {
    std::map<std::array<int, 2>, std::vector<double>> rows;
    std::vector<double> load;
};

// The comp-S parts of one bond, the same on every rank. Every key of the bond is in the map, a key
// that is not cut as one part.
class SSplit {
public:
    bool empty() const { return parts_.empty(); }
    // The parts of key (i, s), ascending in rows; nullptr for a key outside the map.
    const std::vector<SPart>* parts(int i, int s) const;
    // The row ranges of key (i, s) that `rank` applies, ascending and merged; empty if none.
    std::vector<std::pair<int, int>> rows(int i, int s, int rank) const;
    bool holds(int i, int s, int rank) const { return !rows(i, s, rank).empty(); }
    void set(int i, int s, std::vector<SPart> parts) { parts_[{i, s}] = std::move(parts); }
    const std::map<std::array<int, 2>, std::vector<SPart>>& all() const { return parts_; }

private:
    std::map<std::array<int, 2>, std::vector<SPart>> parts_;
};

// The parts of a bond's comp-S keys at np ranks: every key cut at row-sector boundaries into parts
// of about a quarter of the even share of the S work (with min_parts > 0 at least that many where
// its nonzero rows and the ranks allow), the parts placed largest first on the rank with the least
// load (its other terms plus the parts placed so far), ties to the lower key, row and rank. With
// host (the host of every rank, each host holding two ranks or more) whole keys go to hosts first,
// largest first on the host with the least load, and each host cuts and places its keys over its
// own ranks, so a key's parts share a host. load_out: the ranks' loads with the parts.
SSplit place_s_parts(const SCost& cost,
                     int np,
                     int min_parts,
                     std::vector<double>* load_out = nullptr,
                     const std::vector<int>* host = nullptr);
// Whether a bond with n_keys comp-S keys splits them at np ranks under the setting s_split (0 never,
// 1 when np > n_keys, 2 above one rank, -1 as 2 in SU(2) and as 1 in U(1)).
bool s_split_at(int np, int n_keys, int s_split, const SymmetryRules& rules);

// The ranks as a grid of rows × cols: rank r sits in row r / cols and column r % cols.
struct Grid {
    int rows = 1, cols = 1;
    int row_of(int rank) const { return rank / cols; }
    int col_of(int rank) const { return rank % cols; }
    int at(int row, int col) const { return row * cols + col; }
};

// The row boxes of the matvec by cells (Config::mv_box_k, mv_box_j): the P_c ranks of a grid row as
// k × j × p × h, column c = ((h_c · j + j_c) · k + k_c) · p + π_c. Rank (k_c, j_c, π_c) applies the terms
// of slot π_c's keys to the box of panel k_c of the normal side's index of Ψ (rows of the normal block,
// which the product contracts) and panel j_c of the complementary side's (rows of the complementary
// operators, which it writes). With two halves (h = 2, Config::mv_box_adj) the ranks of h_c = 0 apply
// the slot's terms and those of h_c = 1 their adjoints, in the transposed box (reading Ψ[:, J], writing
// σ[K, :]); with one half a rank applies both. Today's cells are (1, P_c, 1, 1).
struct BoxShape {
    int k = 1, j = 1, p = 1, h = 1;
    // Whether the shape differs from the cells': a panel, a slot or a half of more than one.
    bool on() const { return k > 1 || p > 1 || h > 1; }
    int k_of(int col) const { return (col / p) % k; }
    int j_of(int col) const { return (col / (p * k)) % j; }
    int slot_of(int col) const { return col % p; }
    int h_of(int col) const { return col / (p * k * j); }
    // The column of the same panels and slot in half hh.
    int col_in_half(int col, int hh) const { return col % (p * k * j) + hh * p * k * j; }
};

// The row box of k × j panels on a grid row of `cols` columns: the rest slots, and with `adj` two halves
// for the terms and their adjoints when there is more than one panel J and the slots split evenly; else
// one half, the adjoints in the transposed box with their terms. k · j must divide cols.
inline BoxShape make_box(int k, int j, int cols, bool adj) {
    const int slots = cols / (k * j);
    if (adj && j > 1 && slots % 2 == 0)
        return {k, j, slots / 2, 2};
    return {k, j, slots, 1};
}

// The windows of a normal-side operator block (rows × cols: the lengths of its bra and ket sectors) that
// panel k of a row box holds, each {first row, first column, rows, columns}: its columns K(ket), part k
// of c_K of the sector (rows [⌊len·k/c_K⌋, ⌊len·(k + 1)/c_K⌋)), which the plain terms read, and the
// adjoint terms too when the complementary side has more than one panel; with one panel there the
// adjoints read the rows K(bra), the second window. One panel of the normal side: the whole block.
struct BoxWindows {
    std::array<int, 4> win{0, 0, 0, 0}, win2{0, 0, 0, 0};
    long doubles() const { return static_cast<long>(win[2]) * win[3] + static_cast<long>(win2[2]) * win2[3]; }
};
inline BoxWindows box_windows(int rows, int cols, const BoxShape& box, int k) {
    BoxWindows w;
    if (box.k <= 1) {
        w.win = {0, 0, rows, cols};
        return w;
    }
    const auto lo = [&](int len, int part) { return static_cast<int>(static_cast<long>(len) * part / box.k); };
    w.win = {0, lo(cols, k), rows, lo(cols, k + 1) - lo(cols, k)};
    if (box.j == 1)
        w.win2 = {lo(rows, k), 0, lo(rows, k + 1) - lo(rows, k), cols};
    return w;
}

// The slots of a bond's pair keys in the row boxes: per grid row its pair keys (compop_pair_index) in
// their order, the q-th in slot q % slots. The one dealing rule of the row boxes' pair keys.
inline std::map<long long, int> deal_pair_slots(const std::vector<std::vector<long long>>& rows, int slots) {
    std::map<long long, int> at;
    for (const std::vector<long long>& v : rows)
        for (std::size_t q = 0; q < v.size(); ++q)
            at[v[q]] = static_cast<int>(q % static_cast<std::size_t>(std::max(slots, 1)));
    return at;
}

// Rows [lo, hi) of sector `sector` of an operator's row basis.
struct RowRange {
    int sector = 0;
    int lo = 0, hi = 0;
};

// The sector cut of a forming group: its operator rows in `cols` column ranges of about equal cost.
// Sector s holds rows[s] rows of cost[s] each (sectors of cost 0 belong to no column). A boundary
// falls inside a sector whose cost exceeds the column target (unless whole_sectors), else on the
// sector boundary nearest to it. Per column its ranges, ascending. The same on every rank for the
// same input.
std::vector<std::vector<RowRange>> sector_cut(const std::vector<int>& rows,
                                              const std::vector<double>& cost,
                                              int cols,
                                              bool whole_sectors = false);

// The cut of a block under the matvec by cells: per column its row ranges, ascending by sector, at
// most one range of a sector per column; every row of every sector is in exactly one column, a sector
// of no rows in none. Sector s weighs weight[s] per row. The pieces go to the columns the costliest
// first, each onto the column of the least cost so far; a sector without a finite positive weight
// goes whole to the column of the least cost after them. ranges 0: every sector is one piece. 1: a
// sector costlier than a column's share is cut into pieces of that cost and a rest; when the heaviest
// column then passes the share by more than 2 %, the pieces are placed again onto the column with the
// most room under the share, a piece larger than that room (by more than half a row and 1 % of the
// share) cut to fill it and its rest placed later, and the more balanced placement is taken. 2: every
// sector of at least `cols` rows is cut into `cols` equal pieces. A column's pieces of one sector are
// joined into one range. One cut for every operator of the block, so the cells' shares of a term's
// operator partition all its blocks. The same on every rank for the same input.
using CellCut = std::vector<std::vector<RowRange>>;
CellCut cell_cut(const std::vector<int>& rows, const std::vector<double>& weight, int cols, int ranges);

// The owner maps, the grid and the completions of a run. The agreements and the completions are
// collective: every rank calls them in the same order.
class Distribution {
public:
    explicit Distribution(const SymmetryRules& rules) : rules_(rules) {}
    virtual ~Distribution() = default;
    // The symmetry whose sites the owner maps are keyed by.
    const SymmetryRules& rules() const { return rules_; }

    // ---- The communicator
    // This rank, the number of ranks, and whether there is more than one.
    virtual int rank() const = 0;
    virtual int size() const = 0;
    bool distributed() const { return size() > 1; }

    // ---- The grid
    virtual Grid grid() const = 0;
    // All ranks, the ranks of this rank's row, or of its column (ranked by column and by row).
    enum class Axis { All, Row, Col };
    virtual const Comm& axis_comm(Axis a) const = 0;
    // Collectives on an axis: sum n values in place, or assemble the axis ranks' n_loc values in
    // their order. On the host and on the device.
    void axis_sum_host(Axis a, double* v, std::size_t n) const;
    void axis_sum_device(Axis a, double* d_v, std::size_t n) const;
    void axis_allgather_host(Axis a, const double* slice, double* full, std::size_t n_loc) const;
    void axis_allgather_device(Axis a, const double* d_slice, double* d_full, std::size_t n_loc) const;

    // ---- Owner maps
    // Owner of the site pair (mi, mj), unordered (SymmetryRules::pair_site: a spin orbital
    // 2·orbital + spin, or an orbital in SU2 mode): its stored A/B and the 2-index terms that read
    // the pair's operators.
    virtual int pair_owner(int mi, int mj) const = 0;
    // The grid row whose ranks hold the terms of the site pair (mi, mj): its owner's row, or, with
    // the matvec by cells (cells()), the row of the two-level map, all of whose ranks take a share.
    virtual int key_row(int mi, int mj) const { return grid().row_of(pair_owner(mi, mj)); }
    // The matvec by cells: the terms of a row's keys on every rank of the row, each with the formed
    // factors of its column's sectors. The run may take it (cells_run()); a bond takes it when
    // set_bond_cells left it on (a bond whose cells do not fit applies each term on its owner).
    virtual bool cells() const { return false; }
    virtual bool cells_run() const { return false; }
    // Whether the ranks of every grid row share one host: the row exchanges then stay on NCCL's
    // intra-host transports, else they run on host-staged MPI (NCCL's point-to-point between hosts
    // is not used).
    virtual bool row_in_host() const { return true; }
    virtual void set_bond_cells(bool) const {}
    // The cells' cut of the bond's complementary block of `rows` rows per sector: cell_cut under the
    // row weights set for a block of these rows (equal weights otherwise) and the run's row ranges
    // (Config::dist2d_ranges), by the bond's box (box_shape).
    CellCut cell_cut(const std::vector<int>& rows) const;
    // The same cut over `cols` columns instead of the grid's.
    CellCut cell_cut(const std::vector<int>& rows, int cols) const;
    // The fine cut of the bond's row boxes: every range of a column's panel (cell_cut) split into the box's k · p · h
    // parts of equal rows, the column taking part (h_c · k + k_c) · p + π_c, so the columns of panel j share its rows
    // without overlap. Without a box on: cell_cut.
    CellCut fine_cut(const std::vector<int>& rows) const;
    // The row weights of the bond's complementary block, set at the bond's start (the same on every rank).
    void set_cell_weights(std::vector<int> rows, std::vector<double> weight) const;
    // The row boxes of the matvec by cells, of this bond (set_bond_box) or as the run asked; with a
    // shape on, cell_cut gives every column the panel of its j (cut over the j panels), so the columns
    // of one j form and apply the same rows.
    const BoxShape& box_shape() const { return bond_box_set_ ? bond_box_ : box_; }
    const BoxShape& requested_box() const { return box_; }
    // The box of the bond, set at its start (the same on every rank).
    void set_bond_box(const BoxShape& b) const {
        bond_box_ = b;
        bond_box_set_ = true;
    }
    // Sets the shape from the panels of the normal side (k) and of the complementary side (j, 0: the
    // columns over k), with the adjoints on a half of their own where the slots allow (adj, make_box);
    // throws on every rank when k · j does not divide the columns.
    void set_box_shape(int k, int j, bool adj = false);
    // The pair keys of the bond's row boxes, set after its box (set_bond_box): per grid row its pair
    // indices (compop_pair_index), ascending (bond_key_rows), dealt to the box's slots by
    // deal_pair_slots. Empty: none. The same on every rank.
    void set_bond_pair_rows(const std::vector<std::vector<long long>>& rows) const;
    // The slot of pair (mi, mj), mi ≤ mj, in the bond's row boxes: the one deal_pair_slots gave it, or
    // for a pair outside the bond's keys its pair index modulo the slots (SlotTable::of_pair).
    int bond_pair_slot(int mi, int mj) const;
    // Owner of the two-index store key (i, j, slot_i, slot_j) of an A, B, P or Q: the pair owner of
    // its sites.
    int pair_key_owner(int i, int j, int slot_i, int slot_j) const;
    template <class Key>
    int pair_key_owner(const Key& k) const {
        return pair_key_owner(k[0], k[1], k[2], k[3]);
    }
    // Owner of the S key (orbital i, channel s): the S(i, s) values, the cre/des of (i, s) and the
    // S-coupling terms that read them.
    virtual int s_key_owner(int i, int s) const = 0;
    // Owner of a stored operator by its identity: an A or B pair (key (i, j, s, t)) its pair owner,
    // a creator, its adjoint or an S key (key (i, s)) its S-key owner, -1 for an operator every rank
    // holds (and for an anonymous one).
    int owner(const OpId& id) const {
        if (!id.named())
            return -1;
        switch (id.fam) {
            case Fam::A:
            case Fam::B:
                return pair_key_owner(id.key);
            case Fam::Cre:
            case Fam::S:
                return s_key_owner(id.key[0], id.key[1]);
            default:
                return -1;
        }
    }
    // Owner of the term at position `pos` of a list every rank enumerates in the same order (the
    // terms over replicated operators).
    virtual int position_owner(long long pos) const = 0;
    // Owner of an S/H contribution whose source is replicated (block H, identity, parity, site pieces).
    virtual int replicated_owner() const = 0;
    // P/Q forming: the rank that stacks the source pair (mi, mj) and the rank that keeps the output
    // pair (mi, mj).
    virtual int pq_source_owner(int mi, int mj) const = 0;
    virtual int pq_output_owner(int mi, int mj) const = 0;
    // Rows of a packed vector of length n that each rank holds (the Davidson subspace is
    // distributed by rows; the length is padded to a multiple of the rank count).
    virtual std::size_t vector_slice_len(long n) const = 0;

    // The matvec units of this rank: above one rank, stable-sorts `units` by owner and returns
    // this rank's contiguous [lo, hi); at one rank the list is untouched and [0, size).
    template <class T, class Owner>
    std::pair<std::size_t, std::size_t> slice_units(std::vector<T>& units, Owner owner_of) const {
        const int r = rank();
        if (distributed())
            std::stable_sort(units.begin(), units.end(), [&](const T& a, const T& b) {
                return owner_of(a) < owner_of(b);
            });
        std::size_t lo = 0, hi = 0;
        for (std::size_t t = 0; t < units.size(); ++t) {
            if (owner_of(units[t]) < r)
                lo = t + 1;
            if (owner_of(units[t]) <= r)
                hi = t + 1;
        }
        return {lo, hi};
    }

    // ---- Agreement: rank-uniform decisions
    // Replace v by its minimum (agree_max: maximum) over the ranks.
    virtual void agree_min(int& v) const = 0;
    virtual void agree_min(double& v) const = 0;
    virtual void agree_max(int& v) const = 0;
    // Whether every rank holds the same value (a structure hash).
    virtual bool all_agree(std::uint64_t v) const = 0;

    // ---- Completions
    // Sum a full-length host vector of rank partials in place (a σ applied outside the Davidson).
    virtual void sum_host(double* v, std::size_t n) const = 0;
    // Sum a small host array in place (projected matrices, norms, scalars).
    virtual void sum_small(double* v, std::size_t n) const = 0;
    // Make the authority's copy everyone's (Ψ, E, the stop decisions of an iteration).
    virtual void authoritative(void* data, std::size_t bytes) const = 0;
    virtual void authoritative(double& v) const = 0;
    // Device vectors of the distributed Davidson: complete a full-length partial into this rank's
    // slice of n_loc rows, and assemble the full vector from every rank's slice.
    virtual void reduce_scatter_device(const double* d_full, double* d_slice, std::size_t n_loc) const = 0;
    virtual void allgather_device(const double* d_slice, double* d_full, std::size_t n_loc) const = 0;
    // The same two on host vectors (the host Davidson).
    virtual void reduce_scatter_host(const double* full, double* slice, std::size_t n_loc) const = 0;
    virtual void allgather_host(const double* slice, double* full, std::size_t n_loc) const = 0;
    // Complete rank-partial block-sparse operators on the host; they may come back padded to the
    // ranks' common block structure.
    virtual void sum_ops_host(const std::vector<BlockSparseOp*>& ops) const = 0;

    // ---- The S split
    // Whether the comp-S keys of a bond with n_keys keys are split over the ranks (the run's s_split).
    // Rank-uniform: it depends on the rank count, n_keys and the broadcast configuration only.
    bool s_split_on(int n_keys, const Config& cfg) const;
    // The parts of a bond's comp-S keys from their structural cost at this rank count, at least the
    // run's s_split_parts per key (load_out as place_s_parts); by_host: a key's parts share a host
    // (its slab keeps the directed completion).
    SSplit s_split(const SCost& cost,
                   const Config& cfg,
                   std::vector<double>* load_out = nullptr,
                   bool by_host = false) const;
    // The host of a rank: the lowest rank sharing it.
    virtual int host_of(int rank) const = 0;
    // A slab group for keys whose consumers span hosts: completed by an all-reduce, landed everywhere.
    static constexpr int kAllRanks = -1;
    // The slab group of a key cut into parts: the host leader of their ranks when they share one,
    // kAllRanks otherwise.
    virtual int s_parts_group(const std::vector<SPart>& parts) const = 0;

    // ---- comp-S of the matvec
    // How the formed S partials of a bond are completed: not at all (one rank), in a device region
    // by the slab pipeline, or by the host merge. device_formed: the S is formed on the device; cfg
    // the run's configuration (s_device_reduce forces the device region).
    enum class SCompletion { None, DeviceRegion, HostMerge };
    virtual SCompletion s_completion(bool device_formed, const Config& cfg) const = 0;
    // The slab pipeline of the device-region completion. Keys of one group share their slabs; a
    // directed completion delivers a slab to its group's consumer only, a kAllRanks slab to all.
    virtual bool s_slab_directed() const = 0;
    virtual int s_slab_group(int i, int s) const = 0;
    // This rank reads the values of S key (i, s).
    bool s_key_owned(int i, int s) const { return !distributed() || s_key_owner(i, s) == rank(); }
    // Start the completion of one slab of `group`; returns the ticket s_slab_end waits for.
    virtual int s_slab_begin(double* d_slab, std::size_t n, int group) const = 0;
    virtual void s_slab_end(int ticket) const = 0;
    // After s_slab_end: hand the completed slab on inside its group, and whether it holds this
    // rank's values.
    virtual void s_slab_hand_on(double* d_slab, std::size_t n, int group) const = 0;
    virtual bool s_slab_landed(int group) const = 0;

    // ---- P/Q forming
    // Above one rank the P/Q outputs are completed slab by slab in a device region (resident) or
    // by the host merge (classic); the slab completion is started and waited for here.
    virtual int pq_slab_begin(double* d_slab, std::size_t n) const = 0;
    virtual void pq_slab_end(int ticket) const = 0;
    // The column path of the P/Q forming (a grid of several columns, or one column with the
    // reduce-scatter onto the owners): the row exchanges of the source slices and of the completed
    // pieces (every rank of the row sends send_n[c] device doubles at d_send + send_off[c] to the
    // row's column c and receives recv_n[c] from it; blocking), and the completion of a column slab
    // of rows × n_piece doubles by a reduce-scatter in the column, chunk r of n_piece doubles to the
    // column's rank in row r (ended by col_slab_end).
    void row_exchange(const double* d_send,
                      const std::vector<std::size_t>& send_off,
                      const std::vector<std::size_t>& send_n,
                      double* d_recv,
                      const std::vector<std::size_t>& recv_off,
                      const std::vector<std::size_t>& recv_n) const;
    int col_slab_begin(const double* d_slab, double* d_piece, std::size_t n_piece) const;
    void col_slab_end(int ticket) const;
    // After a column slab of row pieces laid out one after the other (row r's at roff[r], rows + 1
    // offsets) was completed in equal chunks of `chunk` doubles, chunk r at the column's rank in row
    // r: every rank sends the parts of its chunk to the rows they belong to and receives its own row's
    // piece into d_piece (roff[r + 1] − roff[r] doubles). Blocking; its device copies run on the
    // collective lane, after the lane's last collective but not after later default-stream work.
    void col_chunks_to_rows(const std::vector<long>& roff, long chunk, const double* d_chunk, double* d_piece) const;

protected:
    // cell_cut's ranges
    int cell_ranges_ = 0;
    BoxShape box_;
    mutable BoxShape bond_box_;
    mutable bool bond_box_set_ = false;
    mutable std::map<long long, int> bond_pair_slots_;

private:
    const SymmetryRules& rules_;
    mutable std::vector<int> cell_rows_;
    mutable std::vector<double> cell_weight_;
};

// One map for sources, outputs and terms over the whole communicator: the pair owner table (or the
// pair round robin), the S keys by site, positions round robin; partials completed by all-reduces
// (a comp-S slab whose owners share a host by a reduce to that host where the node-local device
// communicators are up), Davidson vectors by reduce-scatter and all-gather, rank 0 authoritative.
// Its grid is one column of single-rank rows.
class Dist1D : public Distribution {
public:
    Dist1D(const SymmetryRules& rules, const Comm& comm);
    int rank() const override;
    int size() const override;
    Grid grid() const override { return {size(), 1}; }
    const Comm& axis_comm(Axis a) const override;
    int pair_owner(int mi, int mj) const override;
    int s_key_owner(int i, int s) const override;
    int position_owner(long long pos) const override;
    int replicated_owner() const override { return 0; }
    int pq_source_owner(int mi, int mj) const override { return pair_owner(mi, mj); }
    int pq_output_owner(int mi, int mj) const override { return pair_owner(mi, mj); }
    std::size_t vector_slice_len(long n) const override;
    void agree_min(int& v) const override;
    void agree_min(double& v) const override;
    void agree_max(int& v) const override;
    bool all_agree(std::uint64_t v) const override;
    void sum_host(double* v, std::size_t n) const override;
    void sum_small(double* v, std::size_t n) const override;
    void authoritative(void* data, std::size_t bytes) const override;
    void authoritative(double& v) const override;
    void reduce_scatter_device(const double* d_full, double* d_slice, std::size_t n_loc) const override;
    void allgather_device(const double* d_slice, double* d_full, std::size_t n_loc) const override;
    void reduce_scatter_host(const double* full, double* slice, std::size_t n_loc) const override;
    void allgather_host(const double* slice, double* full, std::size_t n_loc) const override;
    void sum_ops_host(const std::vector<BlockSparseOp*>& ops) const override;
    SCompletion s_completion(bool device_formed, const Config& cfg) const override;
    bool s_slab_directed() const override;
    int s_slab_group(int i, int s) const override;
    int s_slab_begin(double* d_slab, std::size_t n, int group) const override;
    void s_slab_end(int ticket) const override;
    void s_slab_hand_on(double* d_slab, std::size_t n, int group) const override;
    bool s_slab_landed(int group) const override;
    int s_parts_group(const std::vector<SPart>& parts) const override;
    int host_of(int rank) const override;
    int pq_slab_begin(double* d_slab, std::size_t n) const override;
    void pq_slab_end(int ticket) const override;

    // Install the run's balanced pair owner table over the sites of n_orb orbitals on its
    // communicator (collective; no table at one rank). s_weight: the matvec cost of one S key in
    // opposite-spin pair terms (Config::owner_s_weight).
    virtual void install(int n_orb, double s_weight);

protected:
    // The pair line of the run's symmetry over n_orb orbitals (sites, classes, weights).
    PairLine pair_line(int n_orb) const;
    const Comm& comm_;
    // By compop_pair_index; empty: the pair round robin.
    std::vector<int> pair_owner_;
    int sites_per_orbital_ = 2;

private:
    const Comm& self_;
};

// The 2D grid: rows × cols ranks, each row the ranks [row·cols, (row+1)·cols), any column count that
// divides the ranks, wherever the ranks sit. The owner maps and the completions are Dist1D's over all
// ranks; the row and column communicators carry the axis collectives.
class Dist2D final : public Dist1D {
public:
    // The grid of cols columns over comm (0: the ranks per host). Collective. Throws on every rank,
    // with the reason, when np is not a multiple of the columns or an axis communicator does not work.
    // cells: the matvec by cells, the pairs on a two-level map (rows, then the storage column inside
    // the row); ranges: the cut of its sectors (cell_cut); comps_columns: the comp-S slabs complete
    // in their columns (Config::dist2d_comps), else by the directed completion.
    Dist2D(const SymmetryRules& rules,
           const Comm& comm,
           int cols,
           bool cells = false,
           int ranges = 1,
           bool comps_columns = false);
    int key_row(int mi, int mj) const override;
    bool cells() const override { return cells_ && bond_cells_; }
    bool cells_run() const override { return cells_; }
    void set_bond_cells(bool on) const override { bond_cells_ = on; }
    bool row_in_host() const override { return row_in_host_; }
    // With cells, the pairs' rows from the balanced map over the rows and their storage columns
    // round robin inside each row, the pair owners the ranks at (row, column); otherwise Dist1D's map.
    void install(int n_orb, double s_weight) override;
    Grid grid() const override { return grid_; }
    const Comm& axis_comm(Axis a) const override;
    // Several columns complete the comp-S slabs in their columns when comps_columns, not by the
    // directed reduce.
    bool s_slab_directed() const override { return (grid_.cols == 1 || !comps_columns_) && Dist1D::s_slab_directed(); }
    // Whether the axes are split from the run's communicator (more than one row and column): their
    // device communicators then come from comm's, which is made to share its resources with them.
    bool splits_axes() const { return grid_.rows > 1 && grid_.cols > 1; }
    // The device communicators of the axes, split from comm's once comm's device collectives are up
    // (an axis without its own takes comm's MPI transport). Collective. Throws on every rank when an
    // axis cannot have one while comm has one.
    void open_device_axes();
    // The grid and the transport of its axes, for the run's log.
    std::string describe() const;

private:
    Grid grid_;
    bool cells_ = false;
    bool comps_columns_ = false;
    // This bond takes the cells (set at its start, the same on every rank).
    mutable bool bond_cells_ = true;
    bool row_in_host_ = true;
    // The pairs' grid rows by compop_pair_index (cells).
    std::vector<int> key_row_;
    const Comm* row_ = nullptr;
    const Comm* col_ = nullptr;
};

} // namespace compop
