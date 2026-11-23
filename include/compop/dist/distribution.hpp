// How the engine spreads work and data over the ranks: the owner maps (which rank holds, forms or
// applies what) and the completions (how rank partials become complete results). Every rank holds
// the same Distribution and calls its collectives in the same order; every answer is rank-uniform
// except where it names this rank's own share.
#pragma once

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

#include "compop/core/operand_id.hpp"

namespace compop {

struct BlockSparseOp;

// Rows per rank when a vector of length n is split into np equal slices: the length is padded up
// to a multiple of np. n itself at one rank.
inline std::size_t row_slice_len(int n, int np) {
    return np <= 1 ? static_cast<std::size_t>(n)
                   : (static_cast<std::size_t>(n) + np - 1) / static_cast<std::size_t>(np);
}

// The owner maps and the completions of a run. The agreements and the completions are collective:
// every rank calls them in the same order.
class Distribution {
public:
    virtual ~Distribution() = default;

    // ---- The communicator
    // This rank, the number of ranks, and whether there is more than one.
    virtual int rank() const = 0;
    virtual int size() const = 0;
    bool distributed() const { return size() > 1; }

    // ---- Owner maps
    // Owner of the spin-orbital pair (mi, mj), m = 2·orbital + spin, unordered: its stored A/B and
    // the 2-index terms that read the pair's operators.
    virtual int pair_owner(int mi, int mj) const = 0;
    // Owner of the S key (orbital i, spin s): the S(i, s) values, the cre/des of (i, s) and the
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
                return pair_owner(id.key[0] * 2 + id.key[2], id.key[1] * 2 + id.key[3]);
            case Fam::Cre:
            case Fam::S:
                return s_key_owner(id.key[0], id.key[1]);
            default:
                return -1;
        }
    }
    // Owner of the term at position `pos` of a list every rank enumerates in the same order (the
    // U(1) terms over replicated operators, every SU(2) term).
    virtual int position_owner(long long pos) const = 0;
    // Owner of an S/H contribution whose source is replicated (block H, identity, parity, site pieces).
    virtual int replicated_owner() const = 0;
    // P/Q forming: the rank that stacks the source pair (mi, mj) and the rank that keeps the output
    // pair (mi, mj).
    virtual int pq_source_owner(int mi, int mj) const = 0;
    virtual int pq_output_owner(int mi, int mj) const = 0;
    // Rows of a packed vector of length n that each rank holds (the Davidson subspace is
    // distributed by rows; the length is padded to a multiple of the rank count).
    virtual std::size_t vector_slice_len(int n) const = 0;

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

    // ---- comp-S of the matvec
    // How the formed S partials of a bond are completed: not at all (one rank), in a device region
    // by the slab pipeline, or by the host merge. device_formed: the S is formed on the device.
    enum class SCompletion { None, DeviceRegion, HostMerge };
    virtual SCompletion s_completion(bool device_formed) const = 0;
    // The slab pipeline of the device-region completion. Keys of one group share their slabs; a
    // directed completion delivers a slab to its group's consumer only.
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
};

// One map for sources, outputs and terms over the whole communicator: the pair owner table (or the
// pair round robin), the S keys by spin-orbital, positions round robin; partials completed by
// all-reduces (a comp-S slab by a reduce to its owners' host where the node-local device
// communicators are up), Davidson vectors by reduce-scatter and all-gather, rank 0 authoritative.
class Dist1D final : public Distribution {
public:
    int rank() const override;
    int size() const override;
    int pair_owner(int mi, int mj) const override;
    int s_key_owner(int i, int s) const override;
    int position_owner(long long pos) const override;
    int replicated_owner() const override { return 0; }
    int pq_source_owner(int mi, int mj) const override { return pair_owner(mi, mj); }
    int pq_output_owner(int mi, int mj) const override { return pair_owner(mi, mj); }
    std::size_t vector_slice_len(int n) const override;
    void agree_min(int& v) const override;
    void agree_min(double& v) const override;
    void agree_max(int& v) const override;
    void sum_host(double* v, std::size_t n) const override;
    void sum_small(double* v, std::size_t n) const override;
    void authoritative(void* data, std::size_t bytes) const override;
    void authoritative(double& v) const override;
    void reduce_scatter_device(const double* d_full, double* d_slice, std::size_t n_loc) const override;
    void allgather_device(const double* d_slice, double* d_full, std::size_t n_loc) const override;
    void reduce_scatter_host(const double* full, double* slice, std::size_t n_loc) const override;
    void allgather_host(const double* slice, double* full, std::size_t n_loc) const override;
    void sum_ops_host(const std::vector<BlockSparseOp*>& ops) const override;
    SCompletion s_completion(bool device_formed) const override;
    bool s_slab_directed() const override;
    int s_slab_group(int i, int s) const override;
    int s_slab_begin(double* d_slab, std::size_t n, int group) const override;
    void s_slab_end(int ticket) const override;
    void s_slab_hand_on(double* d_slab, std::size_t n, int group) const override;
    bool s_slab_landed(int group) const override;
    int pq_slab_begin(double* d_slab, std::size_t n) const override;
    void pq_slab_end(int ticket) const override;

    // Install the run's balanced pair owner table over n_orb orbitals on the active communicator
    // (collective; no table at one rank). s_weight: the matvec cost of one S key in opposite-spin
    // pair terms (Config::owner_s_weight).
    static void install(int n_orb, double s_weight);
};

// The running run's distribution (util/run_context.hpp), else the process's Dist1D over the active
// communicator, for the call sites that do not receive one.
const Distribution& dist_1d();

} // namespace compop
