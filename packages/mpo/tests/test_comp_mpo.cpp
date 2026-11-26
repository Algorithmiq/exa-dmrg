#include <algorithm>
#include <cmath>
#include <cstdio>

#include "mpo/core/fcidump.hpp"
#include "mpo/core/full_hamiltonian.hpp"
#include "mpo/mpo.hpp"
#include "test_util.hpp"

using namespace mpo;

namespace {
double max_abs_diff(const DenseMatrix& a, const DenseMatrix& b) {
    double m = 0.0;
    for (std::size_t n = 0; n < a.data().size(); ++n)
        m = std::max(m, std::fabs(a.data()[n] - b.data()[n]));
    return m;
}
} // namespace

int main(int argc, char** argv) {
    for (int k = 1; k < argc; ++k) {
        const FCIDUMP fd = read_fcidump(argv[k]);

        // Optimal bipartite/complementary build (no SVD): contraction equals the
        // full Hamiltonian, and bit-exactly equals the reference build_qc_mpo.
        const MPO bip = build_qc_bipartite_mpo(fd);
        const double d_full = max_abs_diff(mpo_to_dense(bip), build_full_hamiltonian(fd));
        const double d_ref = max_abs_diff(mpo_to_dense(bip), mpo_to_dense(build_qc_mpo(fd)));
        std::printf("%-22s bipartite bond=%-4d  max|MPO-fullH|=%.2e  max|MPO-ref|=%.2e\n",
                    argv[k],
                    mpo_max_bond(bip),
                    d_full,
                    d_ref);
        CHECK_CLOSE(d_full, 0.0, 1e-10);
        CHECK_CLOSE(d_ref, 0.0, 1e-10);
    }
    return dmrg_test::summary();
}
