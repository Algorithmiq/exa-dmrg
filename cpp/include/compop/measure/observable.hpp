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

// The measurement framework. A measurement pass visits every bond of the retained MPS once, in
// forward order; a BondVisitor hands each bond to its observables, and each observable takes the
// contributions that are exact at that bond. Under MPI every rank visits every bond with the same
// replicated state; finish() completes the per-rank partials.
#pragma once

#include <cstddef>
#include <vector>

#include "compop/util/run_context.hpp"

namespace compop {

struct DotBlockVec;
struct RenormBlock;
struct SymmetryRules;
struct BlockC;
struct StateBlock;
class GpuBondCtx;

// One bond of a measurement pass.
struct BondContext {
    // The run that visits the bond (its owner maps on run.sym's sites).
    const RunContext& run;
    // The labels of psi, L and R: the run's, U(1) in an Abelian view.
    const SymmetryRules& labels;
    // The two-site state of root `root`, the same on every rank.
    const DotBlockVec& psi;
    // The blocks {0..b-1} and {b+2..K-1}, vacuum blocks at the chain ends.
    const RenormBlock& L;
    const RenormBlock& R;
    int b;
    // The isometry this bond's decimation produced: nullptr at b = 0 and where the pass has none.
    const BlockC* cs = nullptr;
    // The grow stash that holds L's stubbed A/B, or nullptr when they are on the host.
    const GpuBondCtx* sys_stash = nullptr;
    // Every root of the bond in the same bases (nullptr: psi is the only one), and the root psi is.
    const StateBlock* roots = nullptr;
    int root = 0;

    // The roots the bond holds: 1 without a root block.
    int nroots() const;
    // The same bond seen from root i: psi is roots->root(i).
    BondContext root_view(int i) const;
};

// What an observable reads and holds.
struct Needs {
    bool env_pairs = false;       // the environment block's stored pair operators
    bool isometry = false;        // BondContext::cs
    std::size_t output_bytes = 0; // host memory of the results this rank holds during the pass
};

// One quantity measured over a pass: needs() before the pass, enumerate() once per bond, finish()
// after the last bond. finish() is collective and may run after the run that visited the bonds;
// what it needs of the run (the communicator, the configuration) an observable takes from the
// bonds. The results are read from the concrete class.
class Observable {
public:
    virtual ~Observable() = default;
    virtual Needs needs() const = 0;
    virtual void enumerate(const BondContext& bond) = 0;
    virtual void finish() = 0;
};

// The observables of one pass, visited in the order they were added.
class BondVisitor {
public:
    // Adds an observable. The visitor does not own it: it has to outlive the pass.
    void add(Observable& o) { obs_.push_back(&o); }
    // Appends the observables of another visitor.
    void add(const BondVisitor& v) { obs_.insert(obs_.end(), v.obs_.begin(), v.obs_.end()); }
    // The union of the observables' needs; the output bytes add up.
    Needs needs() const;
    // enumerate(c) of every observable, in the order they were added.
    void bond(const BondContext& c) const;

private:
    std::vector<Observable*> obs_;
};

} // namespace compop
