#include <cassert>
#include <cstring>

#include "common/version.hpp"

int main() {
    // Trivial smoke test: the version string exists and is non-empty.
    assert(std::strlen(dmrg::version()) > 0);
    return 0;
}
