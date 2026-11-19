// Dist1D: the engine's one-map distribution, forwarding to the communicator's owner maps and
// collectives.
#include "compop/comm/device_coll.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/comm/mpi_ops.hpp"
#include "compop/core/symmetry.hpp"
#include "compop/dist/distribution.hpp"
#include "compop/util/config.hpp"
#include "compop/util/run_context.hpp"

namespace compop {

int Dist1D::rank() const {
    return compop_mpi().rank;
}

int Dist1D::size() const {
    return compop_mpi().size;
}

int Dist1D::pair_owner(int mi, int mj) const {
    return compop_pair_owner(mi, mj);
}

int Dist1D::s_key_owner(int i, int s) const {
    return compop_s_term_owner(i, s);
}

int Dist1D::position_owner(long long pos) const {
    return static_cast<int>(pos % size());
}

std::size_t Dist1D::vector_slice_len(int n) const {
    return row_slice_len(n, size());
}

void Dist1D::agree_min(int& v) const {
    compop_allreduce_min(v);
}

void Dist1D::agree_min(double& v) const {
    compop_allreduce_min(v);
}

void Dist1D::agree_max(int& v) const {
    compop_allreduce_max(v);
}

bool Dist1D::all_agree(std::uint64_t v) const {
    return compop_all_agree_u64(v);
}

// Ψ-sized, so it takes the device transport when one is up: the host MPI moves such buffers
// through shared-memory copies at a fraction of that rate.
void Dist1D::sum_host(double* v, std::size_t n) const {
    if (compop_nccl_available())
        gpu_allreduce_host_region(v, n);
    else
        compop_allreduce_sum(v, n);
}

void Dist1D::sum_small(double* v, std::size_t n) const {
    compop_allreduce_sum(v, n);
}

void Dist1D::authoritative(void* data, std::size_t bytes) const {
    compop_bcast_bytes(data, bytes);
}

void Dist1D::authoritative(double& v) const {
    compop_bcast_double(v);
}

void Dist1D::reduce_scatter_device(const double* d_full, double* d_slice, std::size_t n_loc) const {
    gpu_reduce_scatter_region(d_full, d_slice, n_loc);
}

void Dist1D::allgather_device(const double* d_slice, double* d_full, std::size_t n_loc) const {
    gpu_allgather_region(d_slice, d_full, n_loc);
}

void Dist1D::reduce_scatter_host(const double* full, double* slice, std::size_t n_loc) const {
    compop_reduce_scatter_doubles(full, slice, n_loc);
}

void Dist1D::allgather_host(const double* slice, double* full, std::size_t n_loc) const {
    compop_allgather_doubles(slice, full, n_loc);
}

void Dist1D::sum_ops_host(const std::vector<BlockSparseOp*>& ops) const {
    compop_allreduce_bsops(ops);
}

// The device region needs a device transport, or the force flag that runs it host-staged.
Distribution::SCompletion Dist1D::s_completion(bool device_formed) const {
    if (size() <= 1)
        return SCompletion::None;
    if (device_formed && (compop_nccl_available() || compop_mpi_gpu_aware() || compop_cfg().s_device_reduce))
        return SCompletion::DeviceRegion;
    return SCompletion::HostMerge;
}

// Directed: a slab's keys share the host of their owners, and its completion is a reduce to that
// host's leader plus a node-local broadcast instead of an all-reduce.
bool Dist1D::s_slab_directed() const {
    const bool ok = compop_node_directed_ok();
    return size() > 1 && ok;
}

int Dist1D::s_slab_group(int i, int s) const {
    return compop_node_leader(compop_s_term_owner(i, s));
}

int Dist1D::s_slab_begin(double* d_slab, std::size_t n, int group) const {
    return s_slab_directed() && group != kAllRanks ? gpu_reduce_region_begin(d_slab, n, group)
                                                   : gpu_allreduce_region_begin(d_slab, n);
}

void Dist1D::s_slab_end(int ticket) const {
    gpu_allreduce_region_end(ticket);
}

void Dist1D::s_slab_hand_on(double* d_slab, std::size_t n, int group) const {
    if (s_slab_directed() && d_slab && group != kAllRanks && group == compop_node_leader(rank()))
        gpu_bcast_region_node(d_slab, n);
}

bool Dist1D::s_slab_landed(int group) const {
    return !s_slab_directed() || group == kAllRanks || group == compop_node_leader(rank());
}

int Dist1D::host_of(int rank) const {
    return compop_node_leader(rank);
}

int Dist1D::s_parts_group(const std::vector<SPart>& parts) const {
    if (!s_slab_directed() || parts.empty())
        return 0;
    const int host = compop_node_leader(parts.front().rank);
    for (const SPart& p : parts)
        if (compop_node_leader(p.rank) != host)
            return kAllRanks;
    return host;
}

int Dist1D::pq_slab_begin(double* d_slab, std::size_t n) const {
    return gpu_allreduce_region_begin(d_slab, n);
}

void Dist1D::pq_slab_end(int ticket) const {
    gpu_allreduce_region_end(ticket);
}

void Dist1D::install(const SymmetryRules& rules, int n_orb, double s_weight) {
    PairLine line;
    line.n_sites = rules.pair_sites(n_orb);
    line.sites_per_orbital = rules.pair_sites(1);
    line.weight = rules.pair_class_weights();
    line.s_key_weight = rules.s_key_weight();
    line.cls.resize(static_cast<std::size_t>(line.n_sites) * (line.n_sites + 1) / 2);
    for (int mj = 0; mj < line.n_sites; ++mj)
        for (int mi = 0; mi <= mj; ++mi)
            line.cls[static_cast<std::size_t>(compop_pair_index(mi, mj))] =
                static_cast<signed char>(rules.pair_class(mi, mj));
    compop_owner_map_setup(line, s_weight);
}

int Distribution::pair_key_owner(int i, int j, int slot_i, int slot_j) const {
    const SymmetryRules& rules = symmetry_rules();
    return pair_owner(rules.pair_site(i, slot_i), rules.pair_site(j, slot_j));
}

const Distribution& dist_1d() {
    if (const RunContext* run = current_run())
        return run->dist;
    static const Dist1D d;
    return d;
}

} // namespace compop
