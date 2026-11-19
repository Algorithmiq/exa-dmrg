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
// C (m × n, ldc) += alpha · op(A) (m × k) · op(B) (k × n), op = transpose when ta / tb.
struct Run {
    int ta = 0, tb = 0, m = 0, n = 0, k = 0, lda = 0, ldb = 0, ldc = 0;
    double alpha = 1.0;
    int lane = 0;
    bool join = false; // the lanes join before it (a colour boundary)
    int lo = 0, hi = 0;
};

// One stage of one chunk: the zero fill of its output extent, then its runs.
struct Step {
    Ref zero;
    long zero_len = 0;
    std::vector<Run> runs;
    std::vector<Ref> a, b, c; // per entry
};

using Program = std::vector<Step>;

// Batched: one batched GEMM per run (the executor). Grouped: one grouped GEMM per colour segment.
// Hybrid: the runs whose GEMMs have at least Options::single_flops as single GEMMs, one call per
// entry on the run's lane, the others batched.
enum class Issue { Batched, Grouped, Hybrid };

struct Options {
    Issue issue = Issue::Batched;
    int reps = 5;
    // Host-synchronize after every zero fill and every step and time the steps on the host clock,
    // as the run's profiling does; otherwise time whole passes with events.
    bool sync_steps = false;
    double single_flops = 2e9;
};

struct Timing {
    double best_s = 0, mean_s = 0; // one pass over the program
    double gemm_s = 0;             // sync_steps: the steps of the best pass without their zero fills
    std::vector<double> step_s;    // sync_steps: per step of the best pass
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
    double setup_s = 0;          // descriptors and plans
    std::uint64_t workspace = 0; // the largest workspace a plan asked for (bytes)
    int failed = 0;              // contractions cuTENSOR refused (skipped)
    std::string error;           // the first refusal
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
    // The library version, 0 without cuTENSOR.
    static std::size_t cutensor_version();
    BsTiming run_cutensor(const std::vector<BsStep>& steps, const Options& o, bool reproducible);
    // Whether cuTENSOR accepts a minimal block-sparse matrix product, and the same with a batch
    // mode (a mode of A, B and C): one line per case with the status.
    std::string cutensor_probe();
    // One untimed execution of step s (its zero fill and its GEMMs or contractions), for the
    // checks of a variant against the executor's result.
    void exec_step(const Program& p, std::size_t s, Issue issue = Issue::Batched);
    void exec_cutensor_step(const std::vector<BsStep>& steps, std::size_t s, bool reproducible);
    std::vector<double> read(const Ref& r, long n) const;

private:
    struct Impl;
    Impl* impl_;
};

} // namespace compop::replay
