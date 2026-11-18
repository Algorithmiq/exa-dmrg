#include "compop/memory/query.hpp"

#include "compop/backend/device.hpp"

namespace compop {

std::size_t mem_device_free() {
    return gpu_free_vram_bytes();
}

std::size_t mem_device_total() {
    return gpu_total_vram_bytes();
}

std::size_t mem_device_baseline() {
    return gpu_bs_clean_free_bytes();
}

std::size_t mem_device_baseline_known() {
    return gpu_bs_clean_free_known();
}

bool mem_park_fits(std::size_t bytes) {
    return compop_park_fits(bytes);
}

} // namespace compop
