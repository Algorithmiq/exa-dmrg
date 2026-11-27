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

// The direction rules of a half sweep. Private to cpp/src/compop.
#pragma once

namespace compop {

// A half sweep over the bonds 0..K-2 of a K-site chain; bond b has the centre sites b and b+1 and
// the blocks L[b-1] = {0..b-1} and R[b+2] = {b+2..K-1}. A forward half visits b = 0..K-2 and grows
// the system side, L[b] from L[b-1] by site b; a backward half visits b = K-2..0 and grows the
// environment side, R[b+1] from R[b+2] by site b+1. The grown side's block of a bond is the source
// of its grow, the other side's block is the opposite one.
class Mirror {
public:
    // A half of direction fwd over a chain of K sites.
    Mirror(bool fwd, int K) : fwd_(fwd), K_(K) {}

    // Whether the half runs forward, and its tag in the log lines ('F' or 'B').
    bool fwd() const { return fwd_; }
    char tag() const { return fwd_ ? 'F' : 'B'; }
    // The block sides: the one the half grows ('L' forward) and the opposite one.
    char side() const { return fwd_ ? 'L' : 'R'; }
    char other_side() const { return fwd_ ? 'R' : 'L'; }
    // The half of the opposite direction.
    Mirror reverse() const { return Mirror(!fwd_, K_); }

    // The bonds in the half's order: the first, the last, the one after b, and whether b is past the last.
    int first() const { return fwd_ ? 0 : K_ - 2; }
    int last() const { return fwd_ ? K_ - 2 : 0; }
    int next(int b) const { return fwd_ ? b + 1 : b - 1; }
    bool done(int b) const { return fwd_ ? b > K_ - 2 : b < 0; }

    // The grown side's block of bond b, its grow's source.
    int source(int b) const { return fwd_ ? b - 1 : b + 2; }
    // The block the grow after bond b builds, indexed by the site it adds.
    int grown(int b) const { return fwd_ ? b : b + 1; }
    // The opposite side's block of bond b; has_other: not the vacuum at the chain end.
    int other(int b) const { return fwd_ ? b + 2 : b - 1; }
    bool has_other(int b) const { return fwd_ ? b <= K_ - 3 : b >= 1; }
    // Whether bond b decimates and grows: not at the half's first bond, whose grown block would be
    // the untruncated single-site block at the chain end.
    bool grows(int b) const { return b != first(); }
    // The grow after bond b: +1 the system side, -1 the environment side, 0 none.
    int grow_dir(int b) const { return grows(b) ? (fwd_ ? 1 : -1) : 0; }
    // Whether the opposite block of bond b is the untruncated single-site block (or the vacuum): the
    // prediction expands it through the identity.
    bool other_untruncated(int b) const { return fwd_ ? other(b) >= K_ - 1 : other(b) <= 0; }

private:
    bool fwd_;
    int K_;
};

} // namespace compop
