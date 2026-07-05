#include <algorithm>
#include <cmath>
#include <cstdio>

#include "common/fcidump.hpp"
#include "common/full_hamiltonian.hpp"
#include "mpo/mpo.hpp"
#include "common/site.hpp"
#include "test_util.hpp"

using namespace dmrg;

namespace {
double max_abs_diff(const DenseMatrix& a, const DenseMatrix& b) {
    double m = 0.0;
    for (std::size_t n = 0; n < a.data().size(); ++n)
        m = std::max(m, std::fabs(a.data()[n] - b.data()[n]));
    return m;
}
}  // namespace

int main(int argc, char** argv) {
    const SiteOperators so = make_site_operators();
    const DenseMatrix I = so.identity.to_dense();
    const DenseMatrix nup = so.n_up.to_dense();
    const DenseMatrix cu = so.cre_up.to_dense();
    const DenseMatrix du = so.des_up.to_dense();

    // Product operator MPO densifies to the Kronecker product.
    {
        MPO m = product_operator_mpo({nup, I});
        CHECK_CLOSE(max_abs_diff(mpo_to_dense(m), kron(nup, I)), 0.0, 1e-12);
    }
    // Composition: (a^dag_up * a_up) on site 0 == n_up on site 0.
    {
        MPO prod = mpo_multiply(product_operator_mpo({cu, I}),
                                product_operator_mpo({du, I}));
        CHECK_CLOSE(max_abs_diff(mpo_to_dense(prod), kron(matmul(cu, du), I)),
                    0.0, 1e-12);
    }
    // Sum: A + A == 2A.
    {
        MPO sum = mpo_add(product_operator_mpo({nup, I}),
                          product_operator_mpo({nup, I}));
        MPO twice = product_operator_mpo({nup, I});
        mpo_scale(twice, 2.0);
        CHECK_CLOSE(max_abs_diff(mpo_to_dense(sum), mpo_to_dense(twice)), 0.0,
                    1e-12);
    }

    // QC Hamiltonian MPO must contract to the full many-body Hamiltonian.
    for (int k = 1; k < argc; ++k) {
        const FCIDUMP fd = read_fcidump(argv[k]);
        const DenseMatrix mh = mpo_to_dense(build_qc_mpo(fd));
        const DenseMatrix fh = build_full_hamiltonian(fd);
        const double d = max_abs_diff(mh, fh);
        std::printf("%-24s max|MPO - fullH| = %.2e\n", argv[k], d);
        CHECK_CLOSE(d, 0.0, 1e-10);
    }

    return dmrg_test::summary();
}
