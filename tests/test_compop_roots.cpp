// The interfaces for several roots of one target sector: the block apply of a linear operator
// equals its apply column by column. Host only, no data.
// Usage: test_compop_roots

#include <cstddef>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "compop/solver/linear_operator.hpp"
#include "test_util.hpp"

using namespace compop;

namespace {

// y = A·x for a dense row-major n × n matrix, host only.
class DenseOp final : public LinearOperator {
public:
    explicit DenseOp(std::vector<double> a, int n) : a_(std::move(a)), n_(n) {}
    int size() const override { return n_; }
    void apply_host(const double* x, double* y) override {
        for (int r = 0; r < n_; ++r) {
            double s = 0.0;
            for (int c = 0; c < n_; ++c)
                s += a_[static_cast<std::size_t>(r) * n_ + c] * x[c];
            y[r] = s;
        }
    }

private:
    std::vector<double> a_;
    int n_;
};

std::vector<double> random_vec(std::size_t n, std::mt19937& rng) {
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::vector<double> v(n);
    for (double& x : v)
        x = u(rng);
    return v;
}

void block_apply() {
    std::printf("[roots] block apply\n");
    std::mt19937 rng(7);
    const int n = 7, a = 3;
    DenseOp op(random_vec(static_cast<std::size_t>(n) * n, rng), n);
    CHECK(op.max_cols() == 1);
    const std::vector<double> X = random_vec(static_cast<std::size_t>(a) * n, rng);
    std::vector<double> Y(static_cast<std::size_t>(a) * n, -1.0), y(static_cast<std::size_t>(n));
    op.apply_block_host(X.data(), Y.data(), a);
    for (int i = 0; i < a; ++i) {
        op.apply_host(X.data() + static_cast<std::size_t>(i) * n, y.data());
        for (int r = 0; r < n; ++r)
            CHECK(Y[static_cast<std::size_t>(i) * n + r] == y[static_cast<std::size_t>(r)]);
    }
    std::vector<double> Z(Y);
    op.apply_block_host(X.data(), Z.data(), 0);
    CHECK(Z == Y);
    bool threw = false;
    try {
        op.apply_block_device(X.data(), Z.data(), a);
    }
    catch (const std::logic_error&) {
        threw = true;
    }
    CHECK(threw);
}

} // namespace

int main() {
    block_apply();
    return dmrg_test::summary();
}
