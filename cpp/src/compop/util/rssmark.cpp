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

#include "compop/util/rssmark.hpp"
#include "compop/util/malloc_compat.hpp"

#include <dlfcn.h>    // dladdr: module + symbol of the faulting instruction
#include <execinfo.h> // backtrace / backtrace_symbols_fd: the crash report
#include <pthread.h>
#include <signal.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/syscall.h> // SYS_gettid: the faulting thread in the crash report
#include <ucontext.h>    // the faulting instruction from the signal context
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>

namespace compop {
namespace {
double read_proc_kb(const char *key) { // key e.g. "VmRSS:" / "VmHWM:"; returns
                                       // MB, 0 if unavailable
    std::ifstream f("/proc/self/status");
    std::string line;
    const std::size_t klen = std::string(key).size();
    while (std::getline(f, line)) {
        if (line.rfind(key, 0) == 0) {
            long kb = 0;
            std::sscanf(line.c_str() + klen, "%ld", &kb);
            return kb / 1024.0;
        }
    }
    return 0.0;
}

// The sampler's fast VmRSS: /proc/self/statm (two integers) instead of the
// multi-line status file.
double read_statm_mb() {
    static const double page_mb = sysconf(_SC_PAGESIZE) / 1048576.0;
    FILE *f = std::fopen("/proc/self/statm", "r");
    if (!f)
        return 0.0;
    long size = 0, resident = 0;
    const int n = std::fscanf(f, "%ld %ld", &size, &resident);
    std::fclose(f);
    return n == 2 ? resident * page_mb : 0.0;
}

std::atomic<double> g_peak_mb{0.0};
void fold_peak(double r) {
    double cur = g_peak_mb.load(std::memory_order_relaxed);
    while (r > cur && !g_peak_mb.compare_exchange_weak(cur, r, std::memory_order_relaxed)) {
    }
}

// --- phase stack
// ---------------------------------------------------------------------------------
constexpr int kMaxDepth = 16;
struct PhaseStack {
    // atomic: the sampler thread reads the slots while their owner writes them
    std::atomic<const char *> names[kMaxDepth] = {};
    std::atomic<int> depth{0};
};
thread_local PhaseStack t_stack;
std::atomic<PhaseStack *> g_sampled{nullptr}; // the stack the sampler reads (the starting thread's)

// Join the sampled stack into a path. A child named "<ancestor>/x" prints as
// "x" under that ancestor ("grow>gpu_proj>fap_exec", not
// "grow>grow/gpu_proj>grow/fap_exec"). Pointers are string literals, so a slot
// read while the owner pops is still a valid string — at worst the sample lands
// one level off.
std::string current_path() {
    PhaseStack *s = g_sampled.load(std::memory_order_acquire);
    const int d = s ? std::min(s->depth.load(std::memory_order_acquire), kMaxDepth) : 0;
    if (d <= 0)
        return "(idle)";
    std::string p;
    for (int i = 0; i < d; ++i) {
        const char *n = s->names[i].load(std::memory_order_relaxed);
        if (!n)
            continue;
        for (int j = i - 1; j >= 0; --j) { // drop an ancestor's "<name>/" prefix from the child
            const char *a = s->names[j].load(std::memory_order_relaxed);
            if (!a)
                continue;
            const std::size_t pl = std::strlen(a);
            if (std::strncmp(n, a, pl) == 0 && n[pl] == '/') {
                n += pl + 1;
                break;
            }
        }
        if (!p.empty())
            p += '>';
        p += n;
    }
    return p;
}

// --- sampler state
// -------------------------------------------------------------------------------
// Heap-allocated and never freed: the sampler thread is detached, so nothing it
// touches may have a static destructor (a process exiting while the thread
// samples would otherwise race the teardown of these objects). rss_sampler_stop
// (run end + atexit) ends the thread in the normal case.
struct SamplerState {
    std::mutex mu; // guards the tables, the sampler configuration and the thread
                   // lifecycle
    std::condition_variable cv;
    std::map<std::string, double> sweep_peaks, bond_peaks;
    std::map<std::string, std::pair<double, double>> sweep_cpu; // per phase path: (wall, process CPU) seconds
    double last_wall = -1.0, last_cpu = 0.0;
    std::atomic<int> bond{-1};
    bool running = false, stop = false, atexit_set = false;
    std::string tag;
    long alarm_next = 0, limit = 0;
    int period_ms = 100;
};
SamplerState &st() {
    static SamplerState *s = new SamplerState;
    return *s;
}

RssPeaks sorted(const std::map<std::string, double> &m) {
    RssPeaks v(m.begin(), m.end());
    std::sort(v.begin(), v.end(), [](const auto &a, const auto &b) { return a.second > b.second; });
    return v;
}

void heap_split(char *buf, std::size_t n) {
    malloc_summary(buf, n);
}

// The largest resident mapping kinds of this process (anonymous, [heap], a file or device by its
// base name — the NVIDIA driver's included) from /proc/self/smaps: where the RSS sits when the
// heap split does not account for it.
void smaps_top(char *buf, std::size_t n) {
    buf[0] = '\0';
    std::FILE *f = std::fopen("/proc/self/smaps", "r");
    if (!f)
        return;
    std::map<std::string, double> kb;
    std::string cur = "anon";
    char line[1024];
    while (std::fgets(line, sizeof line, f)) {
        const char *sp = std::strchr(line, ' ');
        const char *dash = std::strchr(line, '-');
        const char *colon = std::strchr(line, ':');
        if (sp && dash && dash < sp && (!colon || colon > sp)) { // mapping header
            char path[1024] = "";
            std::sscanf(line, "%*s %*s %*s %*s %*s %1023[^\n]", path);
            const char *base = std::strrchr(path, '/');
            cur = path[0] == '\0' ? "anon" : (base ? base + 1 : path);
        }
        else if (std::strncmp(line, "Rss:", 4) == 0)
            kb[cur] += std::atof(line + 4);
    }
    std::fclose(f);
    std::size_t len = 0;
    for (const auto &e : sorted(kb)) {
        if (len + 48 >= n || e.second < 65536.0)
            break;
        len += static_cast<std::size_t>(
            std::snprintf(buf + len, n - len, "%s%s %.1f GB", len ? " · " : "", e.first.c_str(), e.second / 1048576.0));
    }
}

void sampler_loop() {
    SamplerState &S = st();
    std::unique_lock<std::mutex> lk(S.mu);
    while (!S.stop) {
        S.cv.wait_for(lk, std::chrono::milliseconds(S.period_ms), [&] { return S.stop; });
        if (S.stop)
            break;
        lk.unlock();
        const double rss = read_statm_mb();
        const std::string path = current_path();
        const int b = S.bond.load(std::memory_order_relaxed);
        timespec tc{}, tw{};
        clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &tc);
        clock_gettime(CLOCK_MONOTONIC, &tw);
        const double cpu = static_cast<double>(tc.tv_sec) + 1e-9 * static_cast<double>(tc.tv_nsec),
                     wall = static_cast<double>(tw.tv_sec) + 1e-9 * static_cast<double>(tw.tv_nsec);
        lk.lock();
        if (S.last_wall >= 0.0) { // the interval since the last sample goes to the phase sampled now
            auto &acc = S.sweep_cpu[path];
            acc.first += wall - S.last_wall;
            acc.second += cpu - S.last_cpu;
        }
        S.last_wall = wall;
        S.last_cpu = cpu;
        fold_peak(rss);
        double &sp = S.sweep_peaks[path];
        if (rss > sp)
            sp = rss;
        double &bp = S.bond_peaks[path];
        if (rss > bp)
            bp = rss;
        if (S.limit > 0 && rss >= static_cast<double>(S.limit)) {
            char hs[96];
            heap_split(hs, sizeof hs);
            std::fprintf(stderr,
                         "[rss-limit] %s b=%d phase=%s rss=%.0fMB >= "
                         "COMPOP_RSS_LIMIT_MB=%ld (%s) — "
                         "exiting before the kernel OOM killer does\n",
                         S.tag.c_str(),
                         b,
                         path.c_str(),
                         rss,
                         S.limit,
                         hs);
            std::fflush(stderr);
            std::_Exit(3);
        }
        if (S.alarm_next > 0 && rss >= static_cast<double>(S.alarm_next)) {
            char hs[96], mt[320];
            heap_split(hs, sizeof hs);
            smaps_top(mt, sizeof mt);
            std::fprintf(stderr,
                         "[rss-alarm] %s b=%d phase=%s rss=%.0fMB %s · smaps %s\n",
                         S.tag.c_str(),
                         b,
                         path.c_str(),
                         rss,
                         hs,
                         mt);
            std::fflush(stderr);
            while (static_cast<double>(S.alarm_next) <= rss)
                S.alarm_next += 20000;
        }
    }
    S.running = false;
    S.cv.notify_all();
}
} // namespace

namespace {
// One /proc/meminfo field in kB (0 when absent) — the file is a few hundred bytes, so a fresh
// read per call is cheaper than any caching scheme and always current.
double meminfo_kb(const char *key) {
    std::FILE *f = std::fopen("/proc/meminfo", "r");
    if (!f)
        return 0.0;
    char line[256];
    const std::size_t klen = std::strlen(key);
    double kb = 0.0;
    while (std::fgets(line, sizeof line, f))
        if (std::strncmp(line, key, klen) == 0) {
            kb = std::atof(line + klen + 1);
            break;
        }
    std::fclose(f);
    return kb;
}
} // namespace

double rss_mem_total_mb() {
    return meminfo_kb("MemTotal:") / 1024.0;
}
double rss_mem_available_mb() {
    return meminfo_kb("MemAvailable:") / 1024.0;
}

double rss_vmrss_mb() {
    return read_proc_kb("VmRSS:");
}
double rss_vmhwm_mb() {
    return read_proc_kb("VmHWM:");
}

void rss_mark() {
    fold_peak(rss_vmrss_mb());
}

void rss_reset() {
    g_peak_mb.store(0.0);
    SamplerState &S = st();
    std::lock_guard<std::mutex> lk(S.mu);
    S.sweep_peaks.clear();
    S.sweep_cpu.clear();
}

double rss_peak_mb() {
    return g_peak_mb.load();
}

void rss_phase_push(const char *name) {
    PhaseStack &s = t_stack;
    const int d = s.depth.load(std::memory_order_relaxed);
    if (d < kMaxDepth)
        s.names[d].store(name, std::memory_order_relaxed);
    s.depth.store(d + 1, std::memory_order_release);
}

void rss_phase_pop() {
    PhaseStack &s = t_stack;
    const int d = s.depth.load(std::memory_order_relaxed);
    if (d > 0)
        s.depth.store(d - 1, std::memory_order_release);
}

void rss_phase_clear() {
    t_stack.depth.store(0, std::memory_order_release);
}

namespace {
char g_crash_tag[64] = "";
struct sigaction g_prev_segv, g_prev_bus;
std::atomic<int> g_crash_entered{0};
void crash_report(int sig, siginfo_t *si, void *uc_) {
    // One report per process: a fault while reporting, or in a handler this one hands on to, takes
    // the default action at once.
    if (g_crash_entered.exchange(1) != 0) {
        signal(sig, SIG_DFL);
        raise(sig);
        return;
    }
    // Only async-signal-safe calls. The faulting instruction comes from the signal context and is
    // resolved with dladdr — that names the module and symbol even when the stack cannot be walked
    // (a foreign frame, a helper thread, a smashed stack). The phase stack is thread-local, so a
    // fault in a helper thread reports "(none)"; the thread id tells the two apart.
    char buf[400];
    const char *ph = rss_phase_top();
    void *pc = nullptr;
#if defined(__linux__) && defined(__x86_64__)
    if (uc_)
        pc = reinterpret_cast<void *>(static_cast<ucontext_t *>(uc_)->uc_mcontext.gregs[REG_RIP]);
#elif defined(__linux__) && defined(__aarch64__)
    if (uc_)
        pc = reinterpret_cast<void *>(static_cast<ucontext_t *>(uc_)->uc_mcontext.pc);
#endif
    Dl_info dli;
    const bool have = pc && dladdr(pc, &dli) != 0;
#if defined(__linux__)
    const long tid = static_cast<long>(syscall(SYS_gettid));
#else
    uint64_t tid64 = 0;
    pthread_threadid_np(nullptr, &tid64);
    const long tid = static_cast<long>(tid64);
#endif
    int n =
        snprintf(buf,
                 sizeof buf,
                 "[crash] %s signal %d (%s) code %d addr %p tid %ld phase=%s pc %p in %s (%s+0x%lx)\n",
                 g_crash_tag,
                 sig,
                 sig == SIGSEGV  ? "SIGSEGV"
                 : sig == SIGBUS ? "SIGBUS"
                                 : "signal",
                 si ? si->si_code : 0,
                 si ? si->si_addr : nullptr,
                 tid,
                 ph ? ph : "(none)",
                 pc,
                 have && dli.dli_fname ? dli.dli_fname : "?",
                 have && dli.dli_sname ? dli.dli_sname : "?",
                 have && dli.dli_saddr
                     ? static_cast<unsigned long>(static_cast<char *>(pc) - static_cast<char *>(dli.dli_saddr))
                     : (have && dli.dli_fbase
                            ? static_cast<unsigned long>(static_cast<char *>(pc) - static_cast<char *>(dli.dli_fbase))
                            : 0UL));
    if (n > 0)
        (void)!write(2, buf, static_cast<std::size_t>(n < static_cast<int>(sizeof buf) ? n : sizeof buf));
    void *frames[64];
    const int nf = backtrace(frames, 64);
    if (nf > 0)
        backtrace_symbols_fd(frames, nf, 2);
    else
        (void)!write(2, "[crash] (no frames: the unwinder could not walk this stack)\n", 61);
    // Hand on to whatever was installed before (the interpreter's fault handler, or the default).
    const struct sigaction &prev = sig == SIGBUS ? g_prev_bus : g_prev_segv;
    if ((prev.sa_flags & SA_SIGINFO) && prev.sa_sigaction && prev.sa_sigaction != crash_report) {
        sigaction(sig, &prev, nullptr);
        prev.sa_sigaction(sig, si, uc_);
    }
    else if (prev.sa_handler && prev.sa_handler != SIG_IGN && prev.sa_handler != SIG_DFL) {
        sigaction(sig, &prev, nullptr);
        prev.sa_handler(sig);
    }
    signal(sig, SIG_DFL);
    raise(sig);
}
} // namespace

void rss_install_crash_handler(const std::string &tag) {
    snprintf(g_crash_tag, sizeof g_crash_tag, "%s", tag.c_str());
    struct sigaction sa;
    std::memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = crash_report;
    sa.sa_flags = SA_SIGINFO | SA_RESETHAND;
    sigemptyset(&sa.sa_mask);
    // A later run installs it again: the handler found then is this one, and the one it hands on
    // to stays the one found first.
    for (const int sig : {SIGSEGV, SIGBUS}) {
        struct sigaction cur;
        sigaction(sig, nullptr, &cur);
        if ((cur.sa_flags & SA_SIGINFO) && cur.sa_sigaction == crash_report)
            sigaction(sig, &sa, nullptr);
        else
            sigaction(sig, &sa, sig == SIGBUS ? &g_prev_bus : &g_prev_segv);
    }
}

const char *rss_phase_top() {
    PhaseStack &s = t_stack;
    const int d = s.depth.load(std::memory_order_acquire);
    if (d <= 0)
        return nullptr;
    return s.names[(d < kMaxDepth ? d : kMaxDepth) - 1].load(std::memory_order_relaxed);
}

void rss_sampler_start(const std::string &tag, long alarm_mb, long limit_mb, int period_ms) {
    g_sampled.store(&t_stack, std::memory_order_release);
    SamplerState &S = st();
    std::lock_guard<std::mutex> lk(S.mu);
    S.tag = tag;
    S.alarm_next = alarm_mb;
    S.limit = limit_mb;
    S.period_ms = period_ms > 0 ? period_ms : 100;
    if (!S.atexit_set) { // a run that ends by exception never reaches
                         // rss_sampler_stop
        std::atexit(rss_sampler_stop);
        S.atexit_set = true;
    }
    if (S.running)
        return;
    S.running = true;
    S.stop = false;
    std::thread(sampler_loop).detach(); // ended via the stop flag (rss_sampler_stop waits for it)
}

void rss_sampler_stop() {
    SamplerState &S = st();
    std::unique_lock<std::mutex> lk(S.mu);
    if (!S.running)
        return;
    S.stop = true;
    S.cv.notify_all();
    S.cv.wait(lk, [&] { return !S.running; });
    S.stop = false;
}

void rss_set_bond(int b) {
    SamplerState &S = st();
    S.bond.store(b, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(S.mu);
    S.bond_peaks.clear();
}

RssPeaks rss_phase_peaks_sweep() {
    SamplerState &S = st();
    std::lock_guard<std::mutex> lk(S.mu);
    return sorted(S.sweep_peaks);
}

RssCpu rss_phase_cpu_sweep() {
    SamplerState &S = st();
    std::lock_guard<std::mutex> lk(S.mu);
    RssCpu v;
    for (const auto &kv : S.sweep_cpu)
        v.push_back({kv.first, kv.second.first, kv.second.second});
    std::sort(v.begin(), v.end(), [](const auto &a, const auto &b) { return std::get<1>(a) > std::get<1>(b); });
    return v;
}

RssPeaks rss_phase_peaks_bond() {
    SamplerState &S = st();
    std::lock_guard<std::mutex> lk(S.mu);
    return sorted(S.bond_peaks);
}

} // namespace compop
