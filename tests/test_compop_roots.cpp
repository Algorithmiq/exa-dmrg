// The interfaces for several roots of one target sector: the block apply of a linear operator
// equals its apply column by column, and a state block holds its roots and checks their weights.
// Host only, no data.
// Usage: test_compop_roots

#include <cstddef>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "compop/core/state_block.hpp"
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

bool refused(const StateBlock& s) {
    try {
        s.validate();
    }
    catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

void state_block() {
    std::printf("[roots] state block\n");
    DotBlockVec psi;
    psi.blk[1].blocks.push_back({2, 3, DenseMatrix(2, 2, 0.5)});
    StateBlock s = StateBlock::single(psi);
    CHECK(s.nroots() == 1);
    CHECK(s.weight(0) == 1.0);
    CHECK(s.root(0).blk[1].blocks.size() == 1 && s.root(0).blk[1].blocks[0].r0 == 2);
    CHECK(!refused(s));

    s.roots.push_back(psi);
    s.weights.push_back(0.0);
    scal(s.root(1), 2.0);
    CHECK(s.nroots() == 2);
    CHECK(s.root(1).blk[1].blocks[0].m(0, 0) == 1.0 && s.root(0).blk[1].blocks[0].m(0, 0) == 0.5);
    CHECK(!refused(s)); // a zero weight and the sum of the weights are the caller's rule
    StateBlock t = s;
    t.weights[1] = 0.5;
    CHECK(!refused(t));

    t.weights.pop_back();
    CHECK(refused(t));
    t = s;
    t.weights[1] = -0.25;
    CHECK(refused(t));
    t.weights[1] = std::numeric_limits<double>::quiet_NaN();
    CHECK(refused(t));
    t.weights[1] = std::numeric_limits<double>::infinity();
    CHECK(refused(t));
    CHECK(refused(StateBlock{}));
    bool threw = false;
    try {
        (void)s.root(2);
    }
    catch (const std::out_of_range&) {
        threw = true;
    }
    CHECK(threw);
}

} // namespace

int main() {
    block_apply();
    state_block();
    return dmrg_test::summary();
}
