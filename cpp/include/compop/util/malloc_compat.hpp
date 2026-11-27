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
#include <cstdio>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace compop {

struct MallocInfo {
    double arena_mb = 0.0;
    double mmap_mb = 0.0;
    double in_use_mb = 0.0;
    double retained_mb = 0.0;
};

inline bool malloc_info(MallocInfo &info) {
#if defined(__GLIBC__)
// mallinfo2 needs glibc >= 2.33. Older glibc has mallinfo, whose fields are int
// and wrap above 2 GB — a wrapped debug figure beats not building. RHEL8
// is 2.28.
#if __GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 33)
    const struct mallinfo2 mi = mallinfo2();
#else
    const struct mallinfo mi = mallinfo();
#endif
    info.arena_mb = mi.arena / 1048576.0;
    info.mmap_mb = mi.hblkhd / 1048576.0;
    info.in_use_mb = mi.uordblks / 1048576.0;
    info.retained_mb = mi.fordblks / 1048576.0;
    return true;
#else
    (void)info;
    return false;
#endif
}

inline void malloc_summary(char *buf, std::size_t n) {
    MallocInfo info;
    if (malloc_info(info))
        std::snprintf(buf, n, "use=%.0fMB ret=%.0fMB mmap=%.0fMB", info.in_use_mb, info.retained_mb, info.mmap_mb);
    else
        std::snprintf(buf, n, "heap stats unavailable");
}

inline void malloc_trim_if_supported() {
#if defined(__GLIBC__)
    malloc_trim(0);
#endif
}

} // namespace compop
