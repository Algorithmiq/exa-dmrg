#pragma once

// Minimal zero-dependency test helper. Each test is its own executable that
// performs CHECK / CHECK_CLOSE assertions and returns dmrg_test::summary().

#include <cmath>
#include <cstdio>

namespace dmrg_test {

inline int& failures() {
    static int f = 0;
    return f;
}

inline int summary() {
    if (failures() == 0) {
        std::printf("all checks passed\n");
        return 0;
    }
    std::printf("%d check(s) FAILED\n", failures());
    return 1;
}

} // namespace dmrg_test

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::printf("CHECK failed: %s  (%s:%d)\n", #cond, __FILE__, __LINE__); \
            ++dmrg_test::failures();                                               \
        }                                                                          \
    }                                                                              \
    while (0)

#define CHECK_CLOSE(a, b, tol)                                                      \
    do {                                                                            \
        const double _a = (a), _b = (b), _t = (tol);                                \
        if (std::fabs(_a - _b) > _t) {                                              \
            std::printf("CHECK_CLOSE failed: %s ~ %s  (%.12g vs %.12g, tol %.3g)  " \
                        "(%s:%d)\n",                                                \
                        #a,                                                         \
                        #b,                                                         \
                        _a,                                                         \
                        _b,                                                         \
                        _t,                                                         \
                        __FILE__,                                                   \
                        __LINE__);                                                  \
            ++dmrg_test::failures();                                                \
        }                                                                           \
    }                                                                               \
    while (0)
