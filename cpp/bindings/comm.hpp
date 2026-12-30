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

// The `comm` argument of the bindings: an mpi4py communicator, or None for MPI_COMM_WORLD.
#pragma once

#include <nanobind/nanobind.h>

#include <optional>

#include "compop/comm/mpi.hpp"

namespace exa_dmrg {

// The argument as the bindings take it: any object, which comm_handle checks. The stub names it an
// mpi4py communicator.
struct CommArg {
    nanobind::object value;
};

// The engine's handle of the communicator `comm` (comm_mpi.cpp, compiled against the extension's
// MPI); std::nullopt for None, MPI_COMM_WORLD. Reads it with mpi4py's C API, which it imports the
// first time it is given a communicator: never at the import of the extension, since importing
// mpi4py.MPI initializes MPI. Raises TypeError for an object that is not an mpi4py communicator,
// and ValueError for MPI.COMM_NULL or an intercommunicator. Needs the GIL.
std::optional<compop::MpiComm> comm_handle(const std::optional<CommArg>& comm);

} // namespace exa_dmrg

namespace nanobind::detail {

template <>
struct type_caster<exa_dmrg::CommArg> {
    NB_TYPE_CASTER(exa_dmrg::CommArg, const_name("mpi4py.MPI.Comm"))

    bool from_python(handle src, uint8_t, cleanup_list*) noexcept {
        value.value = borrow(src);
        return true;
    }
    static handle from_cpp(const exa_dmrg::CommArg& arg, rv_policy, cleanup_list*) noexcept {
        return arg.value.inc_ref();
    }
};

} // namespace nanobind::detail
