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

} // namespace compop
