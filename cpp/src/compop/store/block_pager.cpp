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

#include "compop/store/block_pager.hpp"
#include "compop/util/cprof.hpp"   // CProfScope -- the A/B read-back uploads
#include "compop/util/rssmark.hpp" // RssPhase

#include <fcntl.h>    // open
#include <sys/stat.h> // fstat
#include <unistd.h>   // getpid, gethostname, read, write, close, lseek

#include <algorithm>
#include <cerrno>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <istream>
#include <memory>
#include <mutex>
#include <ostream>
#include <random>
#include <stdexcept>
#include <streambuf>
#include <thread>
#include <utility>
#include <vector>

#include "compop/backend/transfer.hpp"
#include "compop/comm/mpi.hpp" // share_root_entries: rank 0's directory, the visibility vote
#include "compop/store/residency.hpp"
#include "compop/store/serialize.hpp"
#include "compop/util/config.hpp" // compop_cfg: sync_io

namespace compop {

namespace fs = std::filesystem;

std::string ooc_scratch_root() {
    if (const char* e = std::getenv("COMPOP_SCRATCH"))
        return e;
    if (const char* t = std::getenv("TMPDIR"))
        return t;
    return ".";
}

namespace {
// Unique per-instance scratch suffix "<host>_<pid>_<token>". pid alone is unique per node only —
// two processes on different nodes sharing a scratch root (e.g. MPI ranks with a shared-FS
// TMPDIR) would land in the same directory, and ~BlockPager's remove_all would delete the other
// process's live scratch. The hostname separates nodes; the random token separates this run from
// a crashed run's leftovers under a recycled pid (which has() would otherwise trust as
// well-formed warm-starts).
std::string unique_scratch_suffix() {
    char host[64] = {};
    if (gethostname(host, sizeof(host) - 1) != 0 || host[0] == '\0')
        std::snprintf(host, sizeof(host), "localhost");
    for (char* c = host; *c; ++c)
        if (*c == '/' || *c == '\\' || *c == ':')
            *c = '_';      // keep the suffix path-safe
    std::random_device rd; // non-deterministic; independent of the run's (seeded) RNG use
    char buf[128];
    std::snprintf(buf, sizeof(buf), "%s_%ld_%08x", host, static_cast<long>(getpid()), rd());
    return buf;
}
} // namespace

BlockPager::BlockPager(const std::string& scratch_root, SymMode sym) : sym_(sym) {
    sync_io_ = compop_cfg().sync_io;
    dir_ = (fs::path(scratch_root) / ("compop_ooc_" + unique_scratch_suffix())).string();
    std::error_code ec;
    fs::create_directories(dir_, ec);
    if (ec)
        throw std::runtime_error("BlockPager: cannot create scratch dir '" + dir_ + "': " + ec.message());
}

BlockPager::~BlockPager() {
    std::error_code ec;
    fs::remove_all(dir_, ec); // best-effort cleanup on teardown; ignore errors
}

std::string BlockPager::path(char side, int idx) const {
    return path(std::string("blk_") + side, idx);
}

std::string BlockPager::path(const std::string& tag, int idx) const {
    const std::string& d = !root_dir_.empty() && shared_tag(tag) ? root_dir_ : dir_;
    return (fs::path(d) / (tag + "_" + std::to_string(idx) + ".bin")).string();
}

bool BlockPager::has(const std::string& tag, int idx) const {
    std::error_code ec;
    return fs::exists(path(tag, idx), ec);
}

void BlockPager::remove(const std::string& tag, int idx) const {
    std::error_code ec;
    fs::remove(path(tag, idx), ec);
}

namespace {
// The stream every pager file is written and read through. The serializers emit one header and
// one payload per block, and std::filebuf hands every request above 1 KiB straight to the kernel,
// so a block-sparse operator costs one system call per block. On a network or virtualized file
// system each call is a round trip to the server, and the pager's throughput collapses to that
// latency. This buffer gathers the stream into requests of kPagerBuf bytes in both directions.
constexpr std::size_t kPagerBuf = std::size_t(32) << 20;

// Requests of the read ahead, between which it looks for a cancel.
constexpr std::size_t kPrefetchChunk = std::size_t(64) << 20;

void stamp(const struct stat& st, AbPrefix& p) {
    p.dev = static_cast<std::uint64_t>(st.st_dev);
    p.ino = static_cast<std::uint64_t>(st.st_ino);
    p.size = static_cast<std::uint64_t>(st.st_size);
#if defined(__APPLE__)
    p.mtime_s = static_cast<std::int64_t>(st.st_mtimespec.tv_sec);
    p.mtime_ns = static_cast<std::int64_t>(st.st_mtimespec.tv_nsec);
#else
    p.mtime_s = static_cast<std::int64_t>(st.st_mtim.tv_sec);
    p.mtime_ns = static_cast<std::int64_t>(st.st_mtim.tv_nsec);
#endif
}

// Whether the open file is the one `pre` was read from, unchanged since.
bool same_file(int fd, const AbPrefix& pre) {
    struct stat st;
    if (::fstat(fd, &st) != 0)
        return false;
    AbPrefix now;
    stamp(st, now);
    return now.dev == pre.dev && now.ino == pre.ino && now.size == pre.size && now.mtime_s == pre.mtime_s
           && now.mtime_ns == pre.mtime_ns && pre.n <= pre.size;
}

class PagerFile : public std::streambuf {
public:
    PagerFile(const std::string& p, bool out, bool append = false) : out_(out), buf_(new char[kPagerBuf]) {
        fd_ = out ? ::open(p.c_str(), O_WRONLY | O_CREAT | (append ? O_APPEND : O_TRUNC) | O_CLOEXEC, 0644)
                  : ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
        if (out_)
            setp(buf_.get(), buf_.get() + kPagerBuf);
        else
            setg(buf_.get(), buf_.get(), buf_.get());
    }
    // Reads p, its first bytes from `pre` when they were read from the file as it is now.
    PagerFile(const std::string& p, const AbPrefix* pre) : PagerFile(p, /*out=*/false) {
        if (fd_ < 0 || !pre || pre->n == 0 || !same_file(fd_, *pre))
            return;
        if (::lseek(fd_, static_cast<off_t>(pre->n), SEEK_SET) != static_cast<off_t>(pre->n)) {
            ::lseek(fd_, 0, SEEK_SET);
            return;
        }
        head_ = pre->bytes.get();
        head_end_ = head_ + pre->n;
        setg(head_, head_, head_end_);
    }
    PagerFile(const PagerFile&) = delete;
    PagerFile& operator=(const PagerFile&) = delete;
    ~PagerFile() override {
        if (fd_ >= 0) {
            if (out_)
                drain();
            ::close(fd_);
        }
    }

    bool is_open() const { return fd_ >= 0; }

    // The next n bytes when they lie in the read-ahead prefix, which outlives the stream: the read
    // moves past them and the caller copies them later. Null otherwise (nothing is consumed).
    const char* span(std::size_t n) {
        // std::less, as the get area is either the prefix or buf_.
        const std::less<const char*> lt;
        if (!head_ || lt(gptr(), head_) || !lt(gptr(), head_end_) || n > static_cast<std::size_t>(INT_MAX)
            || static_cast<std::size_t>(egptr() - gptr()) < n)
            return nullptr;
        const char* p = gptr();
        gbump(static_cast<int>(n));
        return p;
    }

    // Writes the buffered tail and closes the file. False if a write or the close failed: a
    // network file system may report a failed write-back only at close.
    bool finish() {
        if (fd_ < 0)
            return false;
        const bool drained = !out_ || drain();
        const bool closed = ::close(fd_) == 0;
        fd_ = -1;
        return drained && closed;
    }

protected:
    int_type overflow(int_type c) override {
        if (!drain())
            return traits_type::eof();
        if (!traits_type::eq_int_type(c, traits_type::eof())) {
            *pptr() = traits_type::to_char_type(c);
            pbump(1);
        }
        return traits_type::not_eof(c);
    }

    int sync() override { return !out_ || drain() ? 0 : -1; }

    // A large request is read straight into the destination once the buffered bytes are used up:
    // the operator payloads are most of every file, and the detour through the buffer copies each
    // of them once more.
    std::streamsize xsgetn(char* s, std::streamsize n) override {
        std::streamsize got = 0;
        while (got < n) {
            const std::streamsize avail = egptr() - gptr();
            if (avail > 0) {
                const std::streamsize k = std::min({avail, n - got, static_cast<std::streamsize>(INT_MAX)});
                std::memcpy(s + got, gptr(), static_cast<std::size_t>(k));
                gbump(static_cast<int>(k));
                got += k;
                continue;
            }
            if (n - got >= static_cast<std::streamsize>(kPagerBuf / 4)) {
                ssize_t r;
                do
                    r = ::read(fd_, s + got, static_cast<std::size_t>(n - got));
                while (r < 0 && errno == EINTR);
                if (r <= 0)
                    break;
                got += r;
                continue;
            }
            if (traits_type::eq_int_type(underflow(), traits_type::eof()))
                break;
        }
        return got;
    }

    int_type underflow() override {
        if (gptr() < egptr())
            return traits_type::to_int_type(*gptr());
        ssize_t n;
        do
            n = ::read(fd_, buf_.get(), kPagerBuf);
        while (n < 0 && errno == EINTR);
        if (n <= 0)
            return traits_type::eof();
        setg(buf_.get(), buf_.get(), buf_.get() + n);
        return traits_type::to_int_type(*gptr());
    }

private:
    // Writes the put area out and empties it.
    bool drain() {
        const char* p = pbase();
        std::size_t left = static_cast<std::size_t>(pptr() - pbase());
        while (left > 0) {
            const ssize_t w = ::write(fd_, p, left);
            if (w < 0) {
                if (errno == EINTR)
                    continue;
                return false;
            }
            p += w;
            left -= static_cast<std::size_t>(w);
        }
        setp(buf_.get(), buf_.get() + kPagerBuf);
        return true;
    }

    bool out_;
    int fd_ = -1;
    std::unique_ptr<char[]> buf_; // uninitialized: a small file touches only the pages it uses
    // The read-ahead prefix served first, if any.
    char* head_ = nullptr;
    char* head_end_ = nullptr;
};

// Shared open/write/throw and open/read boilerplate of the typed save/load pairs below. `plain`
// (Config::sync_io): a plain file stream, which hands every request above its own small buffer
// straight to the kernel.
template <class Writer>
void save_file(const std::string& p, const char* what, bool plain, Writer&& write) {
    if (plain) {
        std::ofstream os(p, std::ios::binary | std::ios::trunc);
        if (!os)
            throw std::runtime_error(std::string(what) + ": cannot open '" + p + "'");
        write(os);
        os.close();
        if (!os)
            throw std::runtime_error(std::string(what) + ": write failed for '" + p + "'");
        return;
    }
    PagerFile fb(p, /*out=*/true);
    if (!fb.is_open())
        throw std::runtime_error(std::string(what) + ": cannot open '" + p + "'");
    std::ostream os(&fb);
    write(os);
    if (!os || !fb.finish())
        throw std::runtime_error(std::string(what) + ": write failed for '" + p + "'");
}
template <class Reader>
auto load_file(const std::string& p, const char* what, bool plain, Reader&& read) {
    if (plain) {
        std::ifstream is(p, std::ios::binary);
        if (!is)
            throw std::runtime_error(std::string(what) + ": cannot open '" + p + "'");
        return read(is);
    }
    PagerFile fb(p, /*out=*/false);
    if (!fb.is_open())
        throw std::runtime_error(std::string(what) + ": cannot open '" + p + "'");
    std::istream is(&fb);
    return read(is);
}
} // namespace

void BlockPager::save(char side, int idx, const RenormBlock& b) const {
    save_file(path(side, idx), "BlockPager::save", sync_io_, [&](std::ostream& os) {
        write_renorm_block(os, b, sym_);
    });
    std::lock_guard<std::mutex> lk(ids_mu_);
    ids_[{side, idx}] = b.id;
}
RenormBlock BlockPager::load(char side, int idx) const {
    RenormBlock b = load_file(path(side, idx), "BlockPager::load", sync_io_, [&](std::istream& is) {
        return read_renorm_block(is, sym_);
    });
    std::lock_guard<std::mutex> lk(ids_mu_);
    const auto it = ids_.find({side, idx});
    if (it != ids_.end())
        b.id = it->second;
    seal_ids(b);
    return b;
}

void BlockPager::share_root_entries() {
    if (compop_mpi().size <= 1 || sync_io_) // under sync_io every rank keeps its own copy
        return;
    std::string root = dir_;
    long long n = static_cast<long long>(root.size());
    compop_bcast_bytes(&n, sizeof n);
    root.resize(static_cast<std::size_t>(n));
    compop_bcast_bytes(root.data(), root.size());
    const std::string probe = (fs::path(root) / "share_probe").string();
    if (compop_mpi().rank == 0) {
        PagerFile f(probe, /*out=*/true);
        if (!f.is_open() || !f.finish())
            throw std::runtime_error("BlockPager: cannot write " + probe);
    }
    compop_barrier();
    std::error_code ec;
    int seen = fs::exists(probe, ec) ? 1 : 0;
    compop_allreduce_min(seen);
    compop_barrier(); // every rank has looked before the probe goes
    if (compop_mpi().rank == 0)
        fs::remove(probe, ec);
    if (!seen)
        return;
    root_dir_ = root;
    root_writer_ = compop_mpi().rank == 0;
}

void BlockPager::save_blockc(const std::string& tag, int idx, const BlockC& c) const {
    if (!root_dir_.empty() && shared_tag(tag) && !root_writer_)
        return; // rank 0 writes the shared copy
    save_file(path(tag, idx), "BlockPager::save_blockc", sync_io_, [&](std::ostream& os) { write_blockc(os, c); });
}
BlockC BlockPager::load_blockc(const std::string& tag, int idx) const {
    return load_file(path(tag, idx), "BlockPager::load_blockc", sync_io_, [](std::istream& is) {
        return read_blockc(is);
    });
}

void BlockPager::save_dotvec(const std::string& tag, int idx, const DotBlockVec& v) const {
    save_file(path(tag, idx), "BlockPager::save_dotvec", sync_io_, [&](std::ostream& os) {
        write_dotblockvec(os, v, sym_);
    });
}
DotBlockVec BlockPager::load_dotvec(const std::string& tag, int idx) const {
    return load_file(path(tag, idx), "BlockPager::load_dotvec", sync_io_, [this](std::istream& is) {
        return read_dotblockvec(is, sym_);
    });
}

// ---- A/B host-offload store (see block_pager.hpp) --------------------------------------------

namespace {
std::string ab_tag(char side) {
    return std::string("ab_") + side;
}
template <class T>
void wr_raw(std::ostream& os, T v) {
    os.write(reinterpret_cast<const char*>(&v), sizeof v);
}
template <class T>
T rd_raw(std::istream& is) {
    T v{};
    is.read(reinterpret_cast<char*>(&v), sizeof v);
    return v;
}
// A spill segment starts with its operator count, negative (−count − 1) when its values are floats.
std::int64_t ab_segment_head(std::size_t count, bool f32) {
    const auto n = static_cast<std::int64_t>(count);
    return f32 ? -n - 1 : n;
}
// The operator count and the value type of a segment head.
std::pair<std::int64_t, bool> ab_segment(std::int64_t head) {
    return head < 0 ? std::make_pair(-(head + 1), true) : std::make_pair(head, false);
}
// n values at src (floats when f32, else doubles, in a byte stream without alignment) as doubles.
void widen_values(const char* src, double* dst, std::size_t n, bool f32) {
    if (!f32) {
        std::memcpy(dst, src, n * sizeof(double));
        return;
    }
    for (std::size_t i = 0; i < n; ++i) {
        float v;
        std::memcpy(&v, src + i * sizeof(float), sizeof(float));
        dst[i] = v;
    }
}
// n values from `in` into dst as doubles.
void read_values(std::istream& in, double* dst, std::size_t n, bool f32) {
    if (!f32) {
        in.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(n * sizeof(double)));
        return;
    }
    std::vector<float> f(n);
    in.read(reinterpret_cast<char*>(f.data()), static_cast<std::streamsize>(n * sizeof(float)));
    for (std::size_t i = 0; i < n; ++i)
        dst[i] = f[i];
}
} // namespace

void BlockPager::save_ab(char side, int idx, const AbOps& ops, bool append) const {
    const std::string p = path(ab_tag(side), idx);
    const bool f32 = ab_fp32_.load(std::memory_order_relaxed);
    const auto write = [&](std::ostream& os) {
        wr_raw<std::int64_t>(os, ab_segment_head(ops.size(), f32));
        for (const auto& kv : ops) {
            for (int e = 0; e < 5; ++e)
                wr_raw<std::int32_t>(os, kv.first[static_cast<std::size_t>(e)]);
            f32 ? write_bsop_f32(os, kv.second) : write_bsop(os, kv.second);
        }
    };
    if (sync_io_) {
        std::ofstream os(p, std::ios::binary | (append ? std::ios::app : std::ios::trunc));
        if (!os)
            throw std::runtime_error("BlockPager: cannot write " + p);
        write(os);
        os.close();
        if (!os)
            throw std::runtime_error("BlockPager: short write " + p);
    }
    else {
        PagerFile fb(p, /*out=*/true, append);
        if (!fb.is_open())
            throw std::runtime_error("BlockPager: cannot write " + p);
        std::ostream os(&fb);
        write(os);
        if (!os || !fb.finish())
            throw std::runtime_error("BlockPager: short write " + p);
    }
    // the instance the spill belongs to: the identity its operators carry
    for (const auto& kv : ops)
        if (kv.second.id.named()) {
            std::lock_guard<std::mutex> lk(ids_mu_);
            ab_ids_[{side, idx}] = kv.second.id.get().blk;
            break;
        }
}

// A spill read into block b must be b's own: one written for an earlier instance of the slot would
// put another block's operators under b's identities.
void BlockPager::check_ab_owner(char side, int idx, const RenormBlock& b) const {
    std::lock_guard<std::mutex> lk(ids_mu_);
    const auto it = ab_ids_.find({side, idx});
    if (it != ab_ids_.end() && it->second != b.id)
        throw std::runtime_error("BlockPager: the A/B spill of slot " + std::string(1, side) + std::to_string(idx)
                                 + " belongs to another instance of the block");
}

void BlockPager::load_ab(char side, int idx, RenormBlock& b, const AbPrefix* pre) const {
    const std::string p = path(ab_tag(side), idx);
    const auto read = [&](std::istream& is) {
        check_ab_owner(side, idx, b);
        while (is.peek() != std::istream::traits_type::eof()) { // one segment per save
            const std::pair<std::int64_t, bool> seg = ab_segment(rd_raw<std::int64_t>(is));
            const std::int64_t n = seg.first;
            const bool f32 = seg.second;
            for (std::int64_t i = 0; i < n; ++i) {
                const int fam = static_cast<int>(rd_raw<std::int32_t>(is));
                std::array<int, 4> k;
                for (int e = 0; e < 4; ++e)
                    k[static_cast<std::size_t>(e)] = static_cast<int>(rd_raw<std::int32_t>(is));
                BlockSparseOp op = f32 ? read_bsop_f32(is) : read_bsop(is);
                auto& store = fam == recipe_code(Fam::A) ? b.A : b.B;
                const auto it = store.m.find(k);
                if (it == store.m.end())
                    throw std::runtime_error("BlockPager: A/B spill key not in the block");
                op.id.set(it->second.id.get()); // the stub's operator
                it->second = std::move(op);     // replace the stub with the real operator
            }
        }
        if (!is)
            throw std::runtime_error("BlockPager: short read " + p);
    };
    if (sync_io_) {
        std::ifstream is(p, std::ios::binary);
        if (!is)
            throw std::runtime_error("BlockPager: missing A/B spill " + p);
        read(is);
    }
    else {
        PagerFile fb(p, pre);
        if (!fb.is_open())
            throw std::runtime_error("BlockPager: missing A/B spill " + p);
        std::istream is(&fb);
        read(is);
    }
    b.ab_stub = false;
}

std::size_t BlockPager::load_ab_device(char side,
                                       int idx,
                                       RenormBlock& b,
                                       GpuBondCtx& reg,
                                       double* dev,
                                       std::size_t cursor,
                                       const AbPrefix* pre) const {
    if (sync_io_)
        return load_ab_device_sync(side, idx, b, reg, dev, cursor);
    const std::string p = path(ab_tag(side), idx);
    PagerFile fb(p, pre);
    if (!fb.is_open())
        throw std::runtime_error("BlockPager: missing A/B spill " + p);
    std::istream is(&fb);
    // The values are read straight into two pinned buffers that take turns going to the device:
    // no host operator is built, and the copies overlap the reads. A block larger than a buffer
    // goes up on its own. Values already in memory (the read-ahead prefix) are copied into a
    // buffer by all threads together once the buffer is full.
    const std::size_t cap = gpu_upload_stage_doubles();
    gpu_upload_stage_begin();
    int sb = 0;
    double* stage = gpu_upload_stage(sb);
    std::size_t sfill = 0, sdev = cursor; // doubles in the current buffer / their device offset
    // A copy from the prefix into the buffer, waiting for the flush.
    struct Pending {
        const char* src;
        // Doubles: the buffer offset and the count.
        std::size_t off, n;
        bool f32; // the source holds floats
    };
    std::vector<Pending> pend;
    auto flush = [&] {
        const long np = static_cast<long>(pend.size());
#pragma omp parallel for schedule(dynamic, 4) if (np > 8)
        for (long i = 0; i < np; ++i) {
            const Pending& q = pend[static_cast<std::size_t>(i)];
            widen_values(q.src, stage + q.off, q.n, q.f32);
        }
        pend.clear();
        CProfScope _u("ooc/ab-upload");
        gpu_upload_stage_issue(sb, dev + sdev, sfill);
        sb ^= 1;
        stage = gpu_upload_stage(sb);
        sfill = 0;
        sdev = cursor;
    };
    check_ab_owner(side, idx, b);
    while (is.peek() != std::istream::traits_type::eof()) { // one segment per save
        const std::pair<std::int64_t, bool> seg = ab_segment(rd_raw<std::int64_t>(is));
        const std::int64_t n = seg.first;
        const bool f32 = seg.second;
        const std::size_t value_bytes = f32 ? sizeof(float) : sizeof(double);
        for (std::int64_t i = 0; i < n; ++i) {
            const int fam = static_cast<int>(rd_raw<std::int32_t>(is));
            std::array<int, 4> k;
            for (int e = 0; e < 4; ++e)
                k[static_cast<std::size_t>(e)] = static_cast<int>(rd_raw<std::int32_t>(is));
            const auto& store = fam == recipe_code(Fam::A) ? b.A : b.B;
            const auto it = store.m.find(k);
            if (it == store.m.end())
                throw std::runtime_error("BlockPager: A/B spill key not in the block");
            const BlockSparseOp& stub = it->second;
            const OpId op_id = make_op_id(b.id, recipe_fam(fam), kViewPlain, k[0], k[1], k[2], k[3]);
            const std::int64_t nb = stream_bsop_values(is, [&](std::int64_t x, int rows, int cols, std::istream& in) {
                if (x >= stub.nblocks() || rows != stub.brows(static_cast<int>(x))
                    || cols != stub.bcols(static_cast<int>(x)))
                    throw std::runtime_error("BlockPager: A/B spill block shape differs from the stub");
                const std::size_t nel = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
                if (nel == 0)
                    return; // an empty payload has no stable pointer to register
                if (nel > cap) {
                    flush();
                    std::unique_ptr<double[]> tmp(new double[nel]);
                    read_values(in, tmp.get(), nel, f32);
                    CProfScope _u("ooc/ab-upload");
                    gpu_region_upload(dev + cursor, tmp.get(), nel);
                    sdev = cursor + nel;
                }
                else {
                    if (sfill + nel > cap)
                        flush();
                    if (const char* src = fb.span(nel * value_bytes))
                        pend.push_back({src, sfill, nel, f32});
                    else
                        read_values(in, stage + sfill, nel, f32);
                    sfill += nel;
                }
                reg.register_resident(make_operand_id(op_id,
                                                      stub.bra[static_cast<std::size_t>(x)],
                                                      stub.ket[static_cast<std::size_t>(x)]),
                                      cursor);
                cursor += nel;
            });
            if (nb != stub.nblocks())
                throw std::runtime_error("BlockPager: A/B spill block count differs from the stub");
        }
    }
    if (!is)
        throw std::runtime_error("BlockPager: short read " + p);
    flush();
    CProfScope _u("ooc/ab-upload");
    gpu_upload_stage_drain();
    return cursor;
}

// One full operator lives at a time: it is read from a plain file stream, and its blocks go up one by
// one with synchronous copies.
std::size_t BlockPager::load_ab_device_sync(char side,
                                            int idx,
                                            RenormBlock& b,
                                            GpuBondCtx& reg,
                                            double* dev,
                                            std::size_t cursor) const {
    const std::string p = path(ab_tag(side), idx);
    std::ifstream is(p, std::ios::binary);
    if (!is)
        throw std::runtime_error("BlockPager: missing A/B spill " + p);
    check_ab_owner(side, idx, b);
    while (is.peek() != std::istream::traits_type::eof()) { // one segment per save
        const std::pair<std::int64_t, bool> seg = ab_segment(rd_raw<std::int64_t>(is));
        const std::int64_t n = seg.first;
        const bool f32 = seg.second;
        for (std::int64_t i = 0; i < n; ++i) {
            const int fam = static_cast<int>(rd_raw<std::int32_t>(is));
            std::array<int, 4> k;
            for (int e = 0; e < 4; ++e)
                k[static_cast<std::size_t>(e)] = static_cast<int>(rd_raw<std::int32_t>(is));
            const BlockSparseOp op = f32 ? read_bsop_f32(is) : read_bsop(is);
            const auto& store = fam == recipe_code(Fam::A) ? b.A : b.B;
            const auto it = store.m.find(k);
            if (it == store.m.end())
                throw std::runtime_error("BlockPager: A/B spill key not in the block");
            const BlockSparseOp& stub = it->second;
            if (stub.nblocks() != op.nblocks())
                throw std::runtime_error("BlockPager: A/B spill block count differs from the stub");
            const OpId op_id = make_op_id(b.id, recipe_fam(fam), kViewPlain, k[0], k[1], k[2], k[3]);
            for (int x = 0; x < op.nblocks(); ++x) {
                const std::vector<double>& v = op.blk[static_cast<std::size_t>(x)].data();
                if (v.size() != static_cast<std::size_t>(stub.brows(x)) * static_cast<std::size_t>(stub.bcols(x)))
                    throw std::runtime_error("BlockPager: A/B spill block shape differs from the stub");
                if (v.empty())
                    continue; // an empty payload has no stable pointer to register
                {
                    CProfScope _u("ooc/ab-upload");
                    gpu_region_upload(dev + cursor, v.data(), v.size());
                }
                reg.register_resident(make_operand_id(op_id,
                                                      stub.bra[static_cast<std::size_t>(x)],
                                                      stub.ket[static_cast<std::size_t>(x)]),
                                      cursor);
                cursor += v.size();
            }
        }
    }
    if (!is)
        throw std::runtime_error("BlockPager: short read " + p);
    return cursor;
}

std::unique_ptr<AbPrefix> BlockPager::read_ab_prefix(char side,
                                                     int idx,
                                                     std::size_t cap,
                                                     const std::atomic<bool>& cancel) const {
    const std::string p = path(ab_tag(side), idx);
    const int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return nullptr;
    struct Closer {
        int fd;
        ~Closer() { ::close(fd); }
    } closer{fd};
    struct stat st;
    if (::fstat(fd, &st) != 0 || st.st_size <= 0)
        return nullptr;
    auto pre = std::make_unique<AbPrefix>();
    pre->side = side;
    pre->idx = idx;
    stamp(st, *pre);
    const std::size_t n = std::min(static_cast<std::size_t>(pre->size), cap);
    if (n == 0)
        return nullptr;
    pre->bytes.reset(new char[n]); // uninitialized: the read writes every byte
    std::size_t got = 0;
    while (got < n) {
        if (cancel.load(std::memory_order_relaxed))
            return nullptr;
        const ssize_t r = ::read(fd, pre->bytes.get() + got, std::min(n - got, kPrefetchChunk));
        if (r < 0 && errno == EINTR)
            continue;
        if (r <= 0)
            return nullptr;
        got += static_cast<std::size_t>(r);
    }
    pre->n = n;
    return pre;
}

bool BlockPager::has_ab(char side, int idx) const {
    return fs::exists(path(ab_tag(side), idx));
}

void BlockPager::remove(char side, int idx) const {
    std::error_code ec;
    fs::remove(path(side, idx), ec);
    fs::remove(path(ab_tag(side), idx), ec);
    std::lock_guard<std::mutex> lk(ids_mu_);
    ids_.erase({side, idx});
    ab_ids_.erase({side, idx});
}

// ---- AbWriter ---------------------------------------------------------------------------------

struct AbWriter::Impl {
    const BlockPager& pager;
    std::thread th;
    std::mutex mu;
    std::condition_variable cv;
    bool stop = false;
    bool busy = false; // exactly one job in flight (submit backpressure)
    char side = 0;
    int idx = -1;
    bool append = false;
    AbOps job;
    std::exception_ptr error; // the first failed write; rethrown to the next submit/wait/drain

    explicit Impl(const BlockPager& p) : pager(p) {
        th = std::thread([this] {
            RssPhase _w("ooc/ab-writer"); // per-thread phase name for the crash report
            std::unique_lock<std::mutex> lk(mu);
            for (;;) {
                cv.wait(lk, [this] { return stop || busy; });
                if (busy) {
                    auto ops = std::move(job);
                    job.clear();
                    const char sd = side;
                    const int ix = idx;
                    const bool app = append;
                    lk.unlock();
                    std::exception_ptr failed;
                    try {
                        pager.save_ab(sd, ix, ops, app); // the write; ops free on scope exit
                    }
                    catch (...) {
                        failed = std::current_exception();
                    }
                    ops.clear();
                    lk.lock();
                    if (failed && !error)
                        error = failed;
                    busy = false;
                    cv.notify_all();
                }
                if (stop && !busy)
                    return;
            }
        });
    }
};

AbWriter::AbWriter(const BlockPager& pager) : impl_(new Impl(pager)) {}

AbWriter::~AbWriter() {
    {
        std::unique_lock<std::mutex> lk(impl_->mu);
        impl_->cv.wait(lk, [this] { return !impl_->busy; });
        impl_->stop = true;
        impl_->cv.notify_all();
    }
    impl_->th.join();
    delete impl_;
}

void AbWriter::submit(char side, int idx, AbOps&& ops, bool append) {
    std::unique_lock<std::mutex> lk(impl_->mu);
    impl_->cv.wait(lk, [this] { return !impl_->busy; }); // backpressure: one job in flight
    if (impl_->error)
        std::rethrow_exception(impl_->error);
    impl_->side = side;
    impl_->idx = idx;
    impl_->append = append;
    impl_->job = std::move(ops);
    impl_->busy = true;
    impl_->cv.notify_all();
}

void AbWriter::wait(char side, int idx) {
    std::unique_lock<std::mutex> lk(impl_->mu);
    impl_->cv.wait(lk, [&] { return !impl_->busy || impl_->side != side || impl_->idx != idx; });
    if (impl_->error)
        std::rethrow_exception(impl_->error);
}

void AbWriter::drain() {
    std::unique_lock<std::mutex> lk(impl_->mu);
    impl_->cv.wait(lk, [this] { return !impl_->busy; });
    if (impl_->error)
        std::rethrow_exception(impl_->error);
}

// ---- AbPrefetch -------------------------------------------------------------------------------

struct AbPrefetch::Impl {
    const BlockPager& pager;
    AbWriter& writer;
    std::thread th;
    std::mutex mu;
    std::condition_variable cv;
    bool stop = false;
    // A read is queued or running.
    bool busy = false;
    // The block of the current read (queued, running or held).
    char side = 0;
    int idx = -1;
    std::size_t cap = 0;
    std::atomic<bool> cancel{false};
    // The finished read.
    std::unique_ptr<AbPrefix> done;

    Impl(const BlockPager& p, AbWriter& w) : pager(p), writer(w) {
        th = std::thread([this] {
            // The thread's phase name for the crash report.
            RssPhase _w("ooc/ab-prefetch");
            std::unique_lock<std::mutex> lk(mu);
            for (;;) {
                cv.wait(lk, [this] { return stop || busy; });
                if (stop)
                    return;
                const char sd = side;
                const int ix = idx;
                const std::size_t c = cap;
                lk.unlock();
                std::unique_ptr<AbPrefix> got;
                try {
                    writer.wait(sd, ix); // the spill write lands first
                    got = pager.read_ab_prefix(sd, ix, c, cancel);
                }
                catch (...) {
                    got.reset(); // the hydration reads the file itself and meets the error there
                }
                lk.lock();
                done = std::move(got);
                busy = false;
                cv.notify_all();
            }
        });
    }

    // Wait for the read in flight to end, stopping it early (caller holds `lk`).
    void stop_read(std::unique_lock<std::mutex>& lk) {
        cancel = true;
        cv.wait(lk, [this] { return !busy; });
        cancel = false;
        done.reset();
    }
};

AbPrefetch::AbPrefetch(const BlockPager& pager, AbWriter& writer) : impl_(std::make_unique<Impl>(pager, writer)) {}

AbPrefetch::~AbPrefetch() {
    {
        std::unique_lock<std::mutex> lk(impl_->mu);
        impl_->stop_read(lk);
        impl_->stop = true;
    }
    impl_->cv.notify_all();
    impl_->th.join();
}

void AbPrefetch::start(char side, int idx, std::size_t cap) {
    {
        std::unique_lock<std::mutex> lk(impl_->mu);
        impl_->stop_read(lk); // the held buffer goes before the next one is read
        impl_->side = side;
        impl_->idx = idx;
        impl_->cap = cap;
        impl_->busy = true;
    }
    impl_->cv.notify_all();
}

std::unique_ptr<AbPrefix> AbPrefetch::take(char side, int idx) {
    std::unique_lock<std::mutex> lk(impl_->mu);
    if (impl_->side != side || impl_->idx != idx)
        return nullptr;
    impl_->cv.wait(lk, [this] { return !impl_->busy; });
    impl_->side = 0;
    impl_->idx = -1;
    return std::move(impl_->done);
}

void AbPrefetch::cancel() {
    std::unique_lock<std::mutex> lk(impl_->mu);
    impl_->stop_read(lk);
    impl_->side = 0;
    impl_->idx = -1;
}

} // namespace compop
