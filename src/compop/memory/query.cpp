#include "compop/memory/query.hpp"

#include "compop/backend/device.hpp"
#include "compop/memory/capacity.hpp"
#include "compop/util/rssmark.hpp"

#include <limits>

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

std::size_t mem_host_room_free() {
    const std::size_t host = mem_capacity().host;
    if (host == 0)
        return std::numeric_limits<std::size_t>::max();
    const std::size_t room = host - host / 10;
    const std::size_t rss = static_cast<std::size_t>(rss_vmrss_mb() * 1048576.0);
    return room > rss ? room - rss : 0;
}

} // namespace compop
