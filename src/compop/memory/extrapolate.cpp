#include "compop/memory/extrapolate.hpp"

#include <algorithm>
#include <map>

namespace compop {

namespace {

// C(n, r) saturating at cap.
long binomial(int n, int r, long cap) {
    if (r < 0 || r > n)
        return 0;
    r = std::min(r, n - r);
    double v = 1.0;
    for (int i = 1; i <= r; ++i) {
        v = v * (n - r + i) / i;
        if (v >= static_cast<double>(cap))
            return cap;
    }
    return std::min(cap, static_cast<long>(v + 0.5));
}

// The orbitals of a block of k sites on `side` of a chain of K.
std::vector<int> side_orbs(char side, int k, int K) {
    std::vector<int> o;
    for (int i = 0; i < k; ++i)
        o.push_back(side == 'L' ? i : K - k + i);
    return o;
}

} // namespace

bool parse_forecast_mode(const std::string& name, ForecastMode* mode) {
    if (name == "conservative")
        *mode = ForecastMode::Conservative;
    else if (name == "scaled")
        *mode = ForecastMode::Scaled;
    else if (name == "off")
        *mode = ForecastMode::Off;
    else
        return false;
    return true;
}

const char* forecast_mode_name(ForecastMode mode) {
    switch (mode) {
        case ForecastMode::Conservative:
            return "conservative";
        case ForecastMode::Scaled:
            return "scaled";
        default:
            return "off";
    }
}

long full_space_dim(int k, SZ q, long cap) {
    if ((q.n + q.two_sz) % 2 != 0)
        return 0;
    const int na = (q.n + q.two_sz) / 2, nb = (q.n - q.two_sz) / 2;
    const long a = binomial(k, na, cap), b = binomial(k, nb, cap);
    if (a == 0 || b == 0)
        return 0;
    return static_cast<double>(a) * static_cast<double>(b) >= static_cast<double>(cap) ? cap : a * b;
}

BlockShape conservative_block_shape(char side, int k, int K, SZ target, int max_bond) {
    BlockShape s;
    s.side = side;
    s.orbs = side_orbs(side, k, K);
    const int rest = K - k;
    const int ta = (target.n + target.two_sz) / 2, tb = (target.n - target.two_sz) / 2;
    int start = 0;
    for (int n = 0; n <= 2 * k; ++n)
        for (int tsz = -n; tsz <= n; tsz += 2) {
            const SZ q(n, tsz);
            const int na = (n + tsz) / 2, nb = (n - tsz) / 2;
            if (na > k || nb > k || ta - na < 0 || ta - na > rest || tb - nb < 0 || tb - nb > rest)
                continue;
            const long d = full_space_dim(k, q, max_bond);
            if (d <= 0)
                continue;
            s.secs.push_back(SecRange{q, start, static_cast<int>(d)});
            start += static_cast<int>(d);
        }
    return s;
}

BlockShape scaled_block_shape(const BlockShape& warm, int K, SZ target, int max_bond) {
    const int k = static_cast<int>(warm.orbs.size());
    const BlockShape cons = conservative_block_shape(warm.side, k, K, target, max_bond);
    std::map<SZ, int> warm_len;
    for (const SecRange& r : warm.secs)
        if (r.len > 0)
            warm_len[r.q] += r.len;
    BlockShape s;
    s.side = warm.side;
    s.orbs = warm.orbs;
    const long dim = std::max(1, warm.dim());
    int start = 0;
    // the conservative block's sectors: the warm-up's scaled, the others at their conservative
    // dimension
    for (const SecRange& r : cons.secs) {
        int len = r.len;
        if (const auto it = warm_len.find(r.q); it != warm_len.end()) {
            const long scaled = (static_cast<long>(it->second) * max_bond + dim - 1) / dim;
            len = static_cast<int>(std::min<long>(std::max<long>(scaled, it->second), r.len));
        }
        s.secs.push_back(SecRange{r.q, start, len});
        start += len;
    }
    return s;
}

} // namespace compop
