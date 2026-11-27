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

// The multi-rank DotBlockVec collective of the bond solve. Private to cpp/src/compop.
#pragma once

#include "compop/core/blockvec.hpp"
#include "compop/dist/distribution.hpp"

namespace compop {

// Multi-rank: sum a rank-partial σ across the ranks in place (the terms are rank-distributed).
// No-op at one rank.
void allreduce_dbv(DotBlockVec& v, const Distribution& dist);

} // namespace compop
