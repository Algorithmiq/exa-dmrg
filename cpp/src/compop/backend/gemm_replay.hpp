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

#include <cstdint>
#include <string>
#include <vector>

// The device side of compop_gemm_replay: GEMM programs over a few device buffers, issued the way
// the matvec executor issues them (batched GEMMs on lanes) or as the variants the replay compares
// (grouped GEMMs, block-sparse contractions). Built with the CUDA backend only.

namespace compop::replay {

// A place in a device buffer: buffer id and element offset.
struct Ref {
    int buf = 0;
    long off = 0;
};

// One batched GEMM over the entries [lo, hi) of its step, row-major:
// C (m × n, ldc) += alpha · op(A) (m × k) · op(B) (k × n), op = transpose when ta / tb; with
// overwrite the batched issue writes C instead (beta 0: the first colour of the executor's slots).
struct Run {
    int ta = 0, tb = 0, m = 0, n = 0, k = 0, lda = 0, ldb = 0, ldc = 0;
    double alpha = 1.0;
    bool overwrite = false;
    int lane = 0;
    // The lanes join before it (a colour boundary).
    bool join = false;
    int lo = 0, hi = 0;
    // Issue::Twins: the index (in the step) of the run issued with this one as one grouped GEMM of
    // two groups (−1: none); the partner itself carries −2 and is skipped.
    int pair = -1;
};

// One stage of one chunk: the zero fill of its output extent, then its runs.
struct Step {
    Ref zero;
    long zero_len = 0;
    std::vector<Run> runs;
    // The operands per entry.
    std::vector<Ref> a, b, c;
};

using Program = std::vector<Step>;

// Batched: one batched GEMM per run (the executor). Grouped: one grouped GEMM per colour segment.
// Hybrid: the runs whose GEMMs have at least Options::single_flops as single GEMMs, one call per
// entry on the run's lane, the others batched. Lt: one cuBLASLt matmul per run over the pointer
// arrays, with the algorithm of the run's shape key (tune_lt). Strided: a run whose A, B and C
// addresses step by fixed strides as one strided batched GEMM, the others batched. LtStrided: the
// strided runs as cuBLASLt strided matmuls, the others as cuBLASLt pointer-array matmuls.
// Gather: every run as strided batched GEMMs; an operand whose addresses do not step by a fixed
// stride is first gathered into the lane's scratch (C: written there and added onto its blocks).
// Twins: Run::pair names the run the call issues together with this one as two groups of one
// grouped GEMM; the other runs batched. Graph: the batched issue captured once into a CUDA graph
// (one per step when the steps are synchronized, else one per pass) and launched per pass. Fused: one
// tile kernel per step (backend/gpu/tile_kernel.cuh): every output block's entries summed into it in
// entry order (the colours in their order); the outputs of a step must be disjoint or equal.
enum class Issue { Batched, Grouped, Hybrid, Lt, Strided, LtStrided, Gather, Twins, Graph, Fused };

struct Options {
    Issue issue = Issue::Batched;
    int reps = 5;
    // Host-synchronize after every zero fill and every step and time the steps on the host clock,
    // as the run's profiling does; otherwise time whole passes with events.
    bool sync_steps = false;
    double single_flops = 2e9;
    // Lt / LtStrided: the algorithm set; 0 = the heuristic's first, 1 = the fastest of the timed
    // candidates, 2 = the fastest where it beats the cuBLAS batched call on the key's run alone
    // (the others stay batched).
    int lt_tuned = 1;
    // Gather: the scratch per lane (doubles); a run that needs more goes in pieces.
    long gather_cap = 64L << 20;
    // Fused: the thread blocks per SM the tile kernel's registers must allow (0: the compiler's choice)
    // and the shared-memory carveout in percent (-1: the driver's choice).
    int tile_min_blocks = 4, tile_carveout = -1;
};

// The cuBLASLt algorithm search over a program's run shapes.
struct LtTuning {
    // Distinct shape keys (transposes, shape, leading dimensions, count bucket).
    int keys = 0;
    // Algorithms timed over all keys.
    int candidates = 0;
    // Keys whose fastest algorithm is not the heuristic's first.
    int not_first = 0;
    // Keys without a cuBLASLt algorithm (they stay on cublasDgemmBatched).
    int unsupported = 0;
    // Wall time of the search.
    double search_s = 0;
    // The keys' runs at their fastest algorithm, one run per key (isolated).
    double best_s = 0;
    // The same at the heuristic's first algorithm.
    double first_s = 0;
    // The same with cublasDgemmBatched.
    double batched_s = 0;
};

// A run's addresses as strides: per operand whether its entries step by one fixed stride (0 allowed
// for A and B).
struct StrideStats {
    // Runs, and those with all three operands strided.
    long runs = 0, strided_runs = 0;
    long entries = 0, strided_entries = 0;
    double flops = 0, strided_flops = 0;
    // Runs per operand that step by a fixed stride.
    long a_ok = 0, b_ok = 0, c_ok = 0;
};

struct Timing {
    // One pass over the program.
    double best_s = 0, mean_s = 0;
    // sync_steps: the steps of the best pass without their zero fills.
    double gemm_s = 0;
    // sync_steps: per step of the best pass.
    std::vector<double> step_s;
    // Graph: capturing and instantiating the graphs.
    double capture_s = 0;
};

// A block-sparse tensor for cuTENSOR: the sections of each mode, the section extents mode by
// mode, and per non-zero block its section coordinates, strides and device location.
struct BsTensor {
    std::vector<std::uint32_t> sections;
    std::vector<std::int64_t> extent;
    std::vector<std::int32_t> coord;
    std::vector<std::int64_t> stride;
    std::vector<Ref> block;
};
// C += alpha · A · B over the modes they share with C missing (C doubles as the output D).
struct BsContraction {
    BsTensor a, b, c;
    std::vector<std::int32_t> mode_a, mode_b, mode_c;
    double alpha = 1.0;
};
struct BsStep {
    Ref zero;
    long zero_len = 0;
    std::vector<BsContraction> list;
};
struct BsTiming {
    Timing t;
    // Descriptors and plans.
    double setup_s = 0;
    // The largest workspace a plan asked for (bytes).
    std::uint64_t workspace = 0;
    // Contractions cuTENSOR refused (skipped).
    int failed = 0;
    // The first refusal.
    std::string error;
};

// The pre-sums as the executor launches them: one gather launch per chunk over its groups. Per group its first slot
// (offset in V), the slot length, its entry range [elo, ehi) and its slots nt (up to 4 side by side, with the same
// sources); per entry its source (a Ψ offset ≥ 0, or ~ a U offset) and its weight.
struct Gather {
    std::vector<int> soff, len, elo, ehi, nt;
    std::vector<int> voff;
    std::vector<double> zeta;
    // Chunk c's groups are [chunk_lo[c], chunk_lo[c + 1]).
    std::vector<int> chunk_lo;
    int psi_buf = 0, u_buf = 1, v_buf = 2;
};

class Device {
public:
    // Allocates the buffers (doubles each) on the device and fills them with values in [-1, 1].
    Device(const std::vector<long>& buf_len, int device, int max_lanes);
    ~Device();
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    std::string describe() const;
    // Passes over the program (one warm-up pass first).
    Timing run(const Program& p, const Options& o);
    // Each run alone on one stream, between events: the seconds of every run, step by step (the
    // fastest of reps).
    std::vector<std::vector<double>> per_run(const Program& p, int reps);
    // The rate of one dense n × n × n GEMM (TF), the device's practical FP64 peak.
    double dense_tf(int n);
    // The rate (TF) of count independent m × n × k GEMMs: mode 0 one batched call, 1 one call per
    // GEMM on one stream, 2 one grouped call of one group.
    double batch_tf(int m, int n, int k, int count, int mode);
    // The cuBLASLt algorithm per run shape key of the program: the heuristic's first top_n
    // candidates, each timed on the key's first run (one stream, best of reps), the fastest kept.
    // Keys tuned by an earlier call keep their algorithm.
    LtTuning tune_lt(const Program& p, int top_n, int reps);
    // Which runs of the program step by fixed strides.
    StrideStats strides(const Program& p);
    // The library version, 0 without cuTENSOR.
    static std::size_t cutensor_version();
    BsTiming run_cutensor(const std::vector<BsStep>& steps, const Options& o, bool reproducible);
    // Whether cuTENSOR accepts a minimal block-sparse matrix product, and the same with a batch
    // mode (a mode of A, B and C): one line per case with the status.
    std::string cutensor_probe();
    // One untimed execution of step s (its zero fill and its GEMMs or contractions), for the
    // checks of a variant against the executor's result.
    void exec_step(const Program& p, std::size_t s, Issue issue = Issue::Batched, int lt_tuned = 1);
    void exec_cutensor_step(const std::vector<BsStep>& steps, std::size_t s, bool reproducible);
    std::vector<double> read(const Ref& r, long n) const;
    // The seconds of one pass over the pre-sums (the fastest of reps, after one warm-up pass).
    double run_gather(const Gather& g, int reps);

private:
    struct Impl;
    Impl* impl_;
};

} // namespace compop::replay
