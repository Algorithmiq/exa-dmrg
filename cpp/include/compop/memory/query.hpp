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

// The memory figures the components read at run time, through the memory component: no component
// queries the device or the host itself (a prek hook checks it). Decisions read the bond's plan
// (RunMemory::bond_plan) where it has one; these serve the safety nets and the reports.

namespace compop {

std::size_t mem_device_free();  // free device memory now (0 without a device)
std::size_t mem_device_total(); // the device's memory (0 without a device)
// The baseline free device memory, measured at the first call of the process, and the same
// without measuring it (0 until a first call).
std::size_t mem_device_baseline();
std::size_t mem_device_baseline_known();
// Whether `bytes` of a parked device buffer fit the host memory free now.
bool mem_park_fits(std::size_t bytes);
// The host memory this rank may still take: the run's host share less its margin and the resident
// memory now (SIZE_MAX without a host share).
std::size_t mem_host_room_free();
// Whether the resident memory takes more than half the rank's host share (true without a host share),
// so that freed memory is worth returning to the system.
bool mem_host_trim_due();

} // namespace compop
