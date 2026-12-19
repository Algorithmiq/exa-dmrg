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

bool mem_host_trim_due() {
    const std::size_t host = mem_capacity().host;
    if (host == 0)
        return true;
    return static_cast<std::size_t>(rss_vmrss_mb() * 1048576.0) > host / 2;
}

} // namespace compop
