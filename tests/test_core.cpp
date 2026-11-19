#include <cassert>
#include <cstring>

#include "compop/util/version.hpp"

int main() {
    // Trivial smoke test: the version string exists and is non-empty.
    assert(std::strlen(compop::version()) > 0);
    return 0;
}
