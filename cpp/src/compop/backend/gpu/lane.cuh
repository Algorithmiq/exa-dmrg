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

#pragma once

#include <cstddef>

#include "compop/backend/gpu/port.hpp"

// The collectives of the windowed matvec (comp_bs.cu) on the collective lane of device_coll.cu.

namespace compop {
struct Comm;
}

namespace compop::detail {

// The stream the window collectives run on when NCCL carries comm's device collectives (the
// collective lane, every collective in one order); nullptr otherwise, when they block on the
// default stream inside the call.
cudaStream_t win_lane(const Comm& comm);
// a columns of an all-gather of n_loc doubles per rank (column i sent from send + i · send_ld and
// received rank after rank at recv + i · recv_ld), or of a reduce-scatter of n_loc · size doubles
// per column (column i from send + i · send_ld) into n_loc (at recv + i · recv_ld). Enqueued on
// `lane` (win_lane), else blocking; `own`: on the windowed communicator where there is one.
// Collective over comm.
void win_allgather(const double* send,
                   std::size_t send_ld,
                   double* recv,
                   std::size_t recv_ld,
                   std::size_t n_loc,
                   int a,
                   const Comm& comm,
                   cudaStream_t lane,
                   bool own);
void win_reduce_scatter(const double* send,
                        std::size_t send_ld,
                        double* recv,
                        std::size_t recv_ld,
                        std::size_t n_loc,
                        int a,
                        const Comm& comm,
                        cudaStream_t lane,
                        bool own);

} // namespace compop::detail
