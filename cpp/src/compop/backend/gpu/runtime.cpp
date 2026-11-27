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

#include "compop/backend/gpu_runtime.hpp"

#include "compop/backend/gpu/port.hpp"

// Whether a CUDA device is usable. Plain host C++ on the runtime API, so this file needs no device
// compiler. A build without a GPU links gpu_stub.cpp instead.

namespace compop {

bool gpu_available() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess)
        return false;
    return n > 0;
}

} // namespace compop
