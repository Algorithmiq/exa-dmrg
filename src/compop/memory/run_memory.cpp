#include "compop/memory/run_memory.hpp"

#include "compop/memory/report.hpp"

namespace compop {

void RunMemory::set_capacity(const Capacity& c) {
    cap_ = c;
    mem_capacity_set(c);
}

void RunMemory::set_forecast(const MemForecast* f) {
    forecast_ = f;
    mem_report_set_forecast(f);
}

} // namespace compop
