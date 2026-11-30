#include <cstdio>
#include <cstring>

#include "compop/util/version.hpp"

int main() {
    // Trivial smoke test: the version string exists and is non-empty. Not assert(): the tests run
    // in Release, whose NDEBUG removes it.
    if (std::strlen(compop::version()) == 0) {
        std::fprintf(stderr, "empty version string\n");
        return 1;
    }
    return 0;
}
