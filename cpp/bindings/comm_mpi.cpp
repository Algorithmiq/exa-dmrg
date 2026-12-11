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

// The `comm` argument read with mpi4py's C API, which needs mpi.h: compiled once per MPI family, as
// mpi4py's own extension is, against the mpi.h of the extension's MPI.

#define OMPI_SKIP_MPICXX  1 // C API only — no deprecated C++ bindings
#define MPICH_SKIP_MPICXX 1
// the extension is built for Python's stable ABI; of mpi4py's C API it needs the communicator only
#define MPI4PY_LIMITED_API                 1
#define MPI4PY_LIMITED_API_SKIP_DATATYPE   1
#define MPI4PY_LIMITED_API_SKIP_STATUS     1
#define MPI4PY_LIMITED_API_SKIP_REQUEST    1
#define MPI4PY_LIMITED_API_SKIP_MESSAGE    1
#define MPI4PY_LIMITED_API_SKIP_OP         1
#define MPI4PY_LIMITED_API_SKIP_GROUP      1
#define MPI4PY_LIMITED_API_SKIP_INFO       1
#define MPI4PY_LIMITED_API_SKIP_ERRHANDLER 1
#define MPI4PY_LIMITED_API_SKIP_SESSION    1
#define MPI4PY_LIMITED_API_SKIP_WIN        1
#define MPI4PY_LIMITED_API_SKIP_FILE       1
#include <mpi4py/mpi4py.h> // includes mpi.h

#include "comm.hpp"

#include <string>

#include "compop/comm/mpi_layer.hpp" // mpi_comm_handle

namespace nb = nanobind;

namespace exa_dmrg {

std::optional<compop::MpiComm> comm_handle(const std::optional<CommArg>& comm) {
    if (!comm || comm->value.is_none())
        return std::nullopt;
    const nb::handle obj = comm->value;
    const auto not_a_comm = [obj] {
        return nb::type_error(("comm must be an mpi4py communicator or None, not "
                               + std::string(nb::str(obj.type().attr("__name__")).c_str()))
                                  .c_str());
    };
    // Without mpi4py.MPI there is no mpi4py communicator: checked first, so that a wrong argument
    // doesn't import it.
    if (!nb::borrow<nb::dict>(PyImport_GetModuleDict()).contains("mpi4py.MPI"))
        throw not_a_comm();
    static bool imported = false;
    if (!imported) {
        if (import_mpi4py() < 0)
            throw nb::python_error();
        imported = true;
    }
    const MPI_Comm* c = PyMPIComm_Get(obj.ptr());
    if (c == nullptr) {
        PyErr_Clear(); // mpi4py's TypeError, replaced by one that says what the argument takes
        throw not_a_comm();
    }
    if (*c == MPI_COMM_NULL)
        throw nb::value_error("comm is MPI.COMM_NULL; a freed communicator is one too");
    int initialized = 0, finalized = 0;
    MPI_Initialized(&initialized);
    MPI_Finalized(&finalized);
    if (initialized != 0 && finalized == 0) {
        int inter = 0;
        MPI_Comm_test_inter(*c, &inter);
        if (inter != 0)
            throw nb::value_error("comm must be an intracommunicator, not an intercommunicator");
    }
    return compop::mpi_comm_handle(*c);
}

} // namespace exa_dmrg
