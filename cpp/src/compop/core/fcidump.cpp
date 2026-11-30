// Copyright 2026 Algorithmiq
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "compop/core/fcidump.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace compop {

namespace {

std::string to_upper(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::toupper(c); });
    return s;
}

// True for the namelist terminator line (&end, $end or a lone '/').
bool is_header_end(const std::string& line) {
    std::string t;
    for (char c : line)
        if (!std::isspace(static_cast<unsigned char>(c)))
            t += c;
    std::string u = to_upper(t);
    return u == "&END" || u == "$END" || u == "/";
}

} // namespace

FCIDUMP read_fcidump(const std::string& path) {
    std::ifstream in(path);
    if (!in)
        throw std::runtime_error("FCIDUMP: cannot open file: " + path);

    FCIDUMP fd;

    // --- Header (Fortran namelist) -------------------------------------------
    // Accumulate lines up to the terminator, then tokenize key=value pairs.
    std::string header;
    std::string line;
    bool header_done = false;
    while (std::getline(in, line)) {
        if (is_header_end(line)) {
            header_done = true;
            break;
        }
        header += ' ';
        header += line;
    }
    if (!header_done)
        throw std::runtime_error("FCIDUMP: header terminator (&END or /) not found");

    // Commas act as separators; turn them into whitespace so a single tokenizer
    // handles both "NORB=10" and "ORBSYM=1,1,1" spread across tokens.
    for (char& c : header)
        if (c == ',')
            c = ' ';

    std::istringstream hs(header);
    std::string tok;
    std::string cur_key; // carries over for list continuations (e.g. ORBSYM)
    while (hs >> tok) {
        std::string key;
        std::string val;
        const auto eq = tok.find('=');
        if (eq != std::string::npos) {
            key = to_upper(tok.substr(0, eq));
            val = tok.substr(eq + 1);
            cur_key = key;
        }
        else {
            key = cur_key; // continuation value for the current key
            val = tok;
        }
        if (val.empty())
            continue; // "KEY=" with the value in the next token

        if (key == "NORB")
            fd.norb = std::stoi(val);
        else if (key == "NELEC")
            fd.nelec = std::stoi(val);
        else if (key == "MS2")
            fd.ms2 = std::stoi(val);
        else if (key == "IUHF")
            fd.uhf = (std::stoi(val) != 0);
        else if (key == "ORBSYM")
            fd.orbsym.push_back(std::stoi(val));
        // ISYM and any other keys are ignored.
    }

    if (fd.norb <= 0)
        throw std::runtime_error("FCIDUMP: NORB missing or invalid");

    const int n = fd.norb;
    const std::size_t n2 = static_cast<std::size_t>(n) * n, n4 = n2 * n2;
    fd.h1e.assign(n2, 0.0);
    fd.h2e.assign(n4, 0.0);

    auto check_index = [n](int idx) {
        if (idx < 0 || idx > n)
            throw std::runtime_error("FCIDUMP: orbital index out of range");
    };
    auto idx4 = [n](int p, int q, int r, int s) { return ((static_cast<std::size_t>(p) * n + q) * n + r) * n + s; };
    // Fill (pq|rs) into H with the given permutational symmetry. eightfold: αα/ββ and the restricted
    // case (full 8-fold, real). fourfold: the αβ block — only e1 pair (p↔q) and e2 pair (r↔s), not the
    // e1↔e2 swap (that maps to the βα block = h2ab(r,s,p,q), resolved in the accessor).
    auto fill2 = [&](std::vector<double>& H, int p, int q, int r, int s, double val, bool eightfold) {
        H[idx4(p, q, r, s)] = val;
        H[idx4(q, p, r, s)] = val;
        H[idx4(p, q, s, r)] = val;
        H[idx4(q, p, s, r)] = val;
        if (eightfold) {
            H[idx4(r, s, p, q)] = val;
            H[idx4(s, r, p, q)] = val;
            H[idx4(r, s, q, p)] = val;
            H[idx4(s, r, q, p)] = val;
        }
    };

    double v;
    int i, j, k, l;

    if (fd.uhf) {
        // --- UHF body (Molpro / Block2 convention): five integral blocks separated by "0.0 0 0 0 0",
        // in the order  αα-2e | ββ-2e | αβ-2e | α-1e | β-1e ,  then the core energy on a final 0 0 0 0. ---
        fd.h1b.assign(n2, 0.0);
        fd.h2bb.assign(n4, 0.0);
        fd.h2ab.assign(n4, 0.0);
        int blk = 0; // 0=αα2e 1=ββ2e 2=αβ2e 3=α1e 4=β1e 5=core
        while (in >> v >> i >> j >> k >> l) {
            check_index(i);
            check_index(j);
            check_index(k);
            check_index(l);
            if (i == 0 && j == 0 && k == 0 && l == 0) {
                if (blk < 5)
                    ++blk; // block separator
                else
                    fd.ecore = v; // final: core energy
                continue;
            }
            const int p = i - 1, q = j - 1, r = k - 1, s = l - 1;
            if (blk <= 2) { // two-electron block
                std::vector<double>& H = (blk == 0) ? fd.h2e : (blk == 1) ? fd.h2bb : fd.h2ab;
                fill2(H, p, q, r, s, v, /*eightfold=*/blk < 2); // αβ (blk==2) is only 4-fold
            }
            else { // one-electron block (k==l==0): 3=α, 4=β
                std::vector<double>& H = (blk == 3) ? fd.h1e : fd.h1b;
                H[static_cast<std::size_t>(p) * n + q] = v;
                H[static_cast<std::size_t>(q) * n + p] = v;
            }
        }
        return fd;
    }

    // --- Restricted body: "value i j k l" records ----------------------------
    while (in >> v >> i >> j >> k >> l) {
        check_index(i);
        check_index(j);
        check_index(k);
        check_index(l);

        if (i == 0 && j == 0 && k == 0 && l == 0) {
            fd.ecore = v;
        }
        else if (k == 0 && l == 0) {
            const int p = i - 1, q = j - 1;
            fd.h1(p, q) = v;
            fd.h1(q, p) = v;
        }
        else {
            const int p = i - 1, q = j - 1, r = k - 1, s = l - 1;
            fill2(fd.h2e, p, q, r, s, v, /*eightfold=*/true);
        }
    }

    return fd;
}

std::uint64_t integral_fingerprint(const FCIDUMP& fd) {
    // FNV-1a over 64-bit words
    std::uint64_t h = 1469598103934665603ull;
    const auto mix = [&h](std::uint64_t w) {
        h ^= w;
        h *= 1099511628211ull;
    };
    const auto bits = [](double v) {
        std::uint64_t w = 0;
        std::memcpy(&w, &v, sizeof w);
        return w;
    };
    mix(static_cast<std::uint64_t>(fd.norb));
    mix(fd.uhf ? 1 : 0);
    mix(bits(fd.ecore));
    for (const std::vector<double>* v : {&fd.h1e, &fd.h1b, &fd.h2e, &fd.h2ab, &fd.h2bb}) {
        mix(static_cast<std::uint64_t>(v->size()));
        for (const double x : *v)
            mix(bits(x));
    }
    return h;
}

} // namespace compop
