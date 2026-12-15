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

// Dist1D: the engine's one-map distribution over its communicator, with the run's pair owner table.
#include "compop/comm/device_coll.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/comm/mpi_ops.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/util/config.hpp"

namespace compop {

Dist1D::Dist1D(const SymmetryRules& rules, const Comm& comm)
    : Distribution(rules),
      comm_(comm),
      self_(compop_mpi_self()) {}

int Dist1D::rank() const {
    return comm_.rank;
}

int Dist1D::size() const {
    return comm_.size;
}

const Comm& Dist1D::axis_comm(Axis a) const {
    return a == Axis::Row ? self_ : comm_;
}

int Dist1D::pair_owner(int mi, int mj) const {
    const long long p = compop_pair_index(mi, mj);
    if (static_cast<std::size_t>(p) < pair_owner_.size())
        return pair_owner_[static_cast<std::size_t>(p)];
    return static_cast<int>(p % size());
}

// With an owner table the S keys go round robin over their sites, spread as evenly as their count
// allows; without one each takes the owner of its diagonal pair.
int Dist1D::s_key_owner(int i, int s) const {
    const int m = i * sites_per_orbital_ + s;
    if (!pair_owner_.empty())
        return m % size();
    return pair_owner(m, m);
}

int Dist1D::position_owner(long long pos) const {
    return static_cast<int>(pos % size());
}

std::size_t Dist1D::vector_slice_len(long n) const {
    return row_slice_len(n, size());
}

void Dist1D::agree_min(int& v) const {
    compop_allreduce_min(v, comm_);
}

void Dist1D::agree_min(double& v) const {
    compop_allreduce_min(v, comm_);
}

void Dist1D::agree_max(int& v) const {
    compop_allreduce_max(v, comm_);
}

bool Dist1D::all_agree(std::uint64_t v) const {
    return compop_all_agree_u64(v, comm_);
}

// Ψ-sized, so it goes through the device collective when NCCL is up: the host MPI moves such
// buffers through shared-memory copies at a fraction of that rate.
void Dist1D::sum_host(double* v, std::size_t n) const {
    if (compop_nccl_available(comm_))
        gpu_allreduce_host_region(v, n, comm_);
    else
        compop_allreduce_sum(v, n, comm_);
}

void Dist1D::sum_small(double* v, std::size_t n) const {
    compop_allreduce_sum(v, n, comm_);
}

void Dist1D::authoritative(void* data, std::size_t bytes) const {
    compop_bcast_bytes(data, bytes, 0, comm_);
}

void Dist1D::authoritative(double& v) const {
    compop_bcast_double(v, 0, comm_);
}

void Dist1D::reduce_scatter_device(const double* d_full, double* d_slice, std::size_t n_loc) const {
    gpu_reduce_scatter_region(d_full, d_slice, n_loc, comm_);
}

void Dist1D::allgather_device(const double* d_slice, double* d_full, std::size_t n_loc) const {
    gpu_allgather_region(d_slice, d_full, n_loc, comm_);
}

void Dist1D::reduce_scatter_host(const double* full, double* slice, std::size_t n_loc) const {
    compop_reduce_scatter_doubles(full, slice, n_loc, comm_);
}

void Dist1D::allgather_host(const double* slice, double* full, std::size_t n_loc) const {
    compop_allgather_doubles(slice, full, n_loc, comm_);
}

void Dist1D::sum_ops_host(const std::vector<BlockSparseOp*>& ops) const {
    compop_allreduce_bsops(ops, comm_);
}

// The device region needs a device transport, or the force flag that runs it host-staged.
Distribution::SCompletion Dist1D::s_completion(bool device_formed, const Config& cfg) const {
    if (size() <= 1)
        return SCompletion::None;
    if (device_formed && (compop_nccl_available(comm_) || compop_mpi_gpu_aware() || cfg.s_device_reduce))
        return SCompletion::DeviceRegion;
    return SCompletion::HostMerge;
}

// Directed: a slab's keys share the host of their owners, and its completion is a reduce to that
// host's leader plus a node-local broadcast instead of an all-reduce.
bool Dist1D::s_slab_directed() const {
    const bool ok = compop_node_directed_ok(comm_);
    return size() > 1 && ok;
}

int Dist1D::s_slab_group(int i, int s) const {
    return compop_node_leader(s_key_owner(i, s), comm_);
}

int Dist1D::s_slab_begin(double* d_slab, std::size_t n, int group) const {
    return s_slab_directed() && group != kAllRanks ? gpu_reduce_region_begin(d_slab, n, group, comm_)
                                                   : gpu_allreduce_region_begin(d_slab, n, comm_);
}

void Dist1D::s_slab_end(int ticket) const {
    gpu_allreduce_region_end(ticket);
}

void Dist1D::s_slab_hand_on(double* d_slab, std::size_t n, int group) const {
    if (s_slab_directed() && d_slab && group != kAllRanks && group == compop_node_leader(rank(), comm_))
        gpu_bcast_region_node(d_slab, n, comm_);
}

bool Dist1D::s_slab_landed(int group) const {
    return !s_slab_directed() || group == kAllRanks || group == compop_node_leader(rank(), comm_);
}

int Dist1D::host_of(int rank) const {
    return compop_node_leader(rank, comm_);
}

int Dist1D::s_parts_group(const std::vector<SPart>& parts) const {
    if (!s_slab_directed() || parts.empty())
        return 0;
    const int host = compop_node_leader(parts.front().rank, comm_);
    for (const SPart& p : parts)
        if (compop_node_leader(p.rank, comm_) != host)
            return kAllRanks;
    return host;
}

int Dist1D::pq_slab_begin(double* d_slab, std::size_t n) const {
    return gpu_allreduce_region_begin(d_slab, n, comm_);
}

void Dist1D::pq_slab_end(int ticket) const {
    gpu_allreduce_region_end(ticket);
}

PairLine Dist1D::pair_line(int n_orb) const {
    const SymmetryRules& r = rules();
    PairLine line;
    line.n_sites = r.pair_sites(n_orb);
    line.sites_per_orbital = r.pair_sites(1);
    line.weight = r.pair_class_weights();
    line.s_key_weight = r.s_key_weight();
    line.cls.resize(static_cast<std::size_t>(line.n_sites) * (line.n_sites + 1) / 2);
    for (int mj = 0; mj < line.n_sites; ++mj)
        for (int mi = 0; mi <= mj; ++mi)
            line.cls[static_cast<std::size_t>(compop_pair_index(mi, mj))] =
                static_cast<signed char>(r.pair_class(mi, mj));
    return line;
}

void Dist1D::install(int n_orb, double s_weight) {
    const PairLine line = pair_line(n_orb);
    sites_per_orbital_ = line.sites_per_orbital;
    pair_owner_ = compop_owner_map(line, s_weight, comm_);
}

int Distribution::pair_key_owner(int i, int j, int slot_i, int slot_j) const {
    return pair_owner(rules_.pair_site(i, slot_i), rules_.pair_site(j, slot_j));
}

} // namespace compop
