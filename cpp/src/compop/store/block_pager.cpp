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

#include <fcntl.h> // open
#include <omp.h>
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
#include <functional>
#include <istream>
#include <limits>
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
#include "compop/core/symmetry.hpp"
#include "compop/store/residency.hpp"
#include "compop/store/serialize.hpp"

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

// Shared open/write/throw and open/read boilerplate of the typed save/load pairs below.
template <class Writer>
void save_file(const std::string& p, const char* what, Writer&& write) {
    PagerFile fb(p, /*out=*/true);
    if (!fb.is_open())
        throw std::runtime_error(std::string(what) + ": cannot open '" + p + "'");
    std::ostream os(&fb);
    write(os);
    if (!os || !fb.finish())
        throw std::runtime_error(std::string(what) + ": write failed for '" + p + "'");
}
template <class Reader>
auto load_file(const std::string& p, const char* what, Reader&& read) {
    PagerFile fb(p, /*out=*/false);
    if (!fb.is_open())
        throw std::runtime_error(std::string(what) + ": cannot open '" + p + "'");
    std::istream is(&fb);
    return read(is);
}
} // namespace

void BlockPager::save(char side, int idx, const RenormBlock& b) const {
    save_file(path(side, idx), "BlockPager::save", [&](std::ostream& os) { write_renorm_block(os, b, sym_); });
    std::lock_guard<std::mutex> lk(ids_mu_);
    ids_[{side, idx}] = b.id;
}
RenormBlock BlockPager::load(char side, int idx) const {
    RenormBlock b =
        load_file(path(side, idx), "BlockPager::load", [&](std::istream& is) { return read_renorm_block(is, sym_); });
    std::lock_guard<std::mutex> lk(ids_mu_);
    const auto it = ids_.find({side, idx});
    if (it != ids_.end())
        b.id = it->second;
    seal_ids(b);
    return b;
}

void BlockPager::share_root_entries() {
    if (compop_mpi().size <= 1)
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
    save_file(path(tag, idx), "BlockPager::save_blockc", [&](std::ostream& os) { write_blockc(os, c); });
}
BlockC BlockPager::load_blockc(const std::string& tag, int idx) const {
    return load_file(path(tag, idx), "BlockPager::load_blockc", [](std::istream& is) { return read_blockc(is); });
}

void BlockPager::save_dotvec(const std::string& tag, int idx, const DotBlockVec& v) const {
    save_file(path(tag, idx), "BlockPager::save_dotvec", [&](std::ostream& os) { write_dotblockvec(os, v, sym_); });
}
DotBlockVec BlockPager::load_dotvec(const std::string& tag, int idx) const {
    return load_file(path(tag, idx), "BlockPager::load_dotvec", [this](std::istream& is) {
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

// An image spill starts with {kImageHead, flags (1: float values), values, keys}, then the values.
constexpr std::int64_t kImageHead = std::numeric_limits<std::int64_t>::min();
constexpr std::size_t kImageHeadBytes = 4 * sizeof(std::int64_t);
// Values per read task of an image.
constexpr std::size_t kImagePiece = (std::size_t{4} << 20) / sizeof(double);

// A spill file read at offsets: from the read-ahead prefix where it holds the bytes (and still
// matches the file), else from the file. Reads may run on several threads at once.
class SpillReader {
public:
    SpillReader(const std::string& p, const AbPrefix* pre) : fd_(::open(p.c_str(), O_RDONLY | O_CLOEXEC)) {
        if (fd_ >= 0 && pre && pre->n > 0 && same_file(fd_, *pre)) {
            head_ = pre->bytes.get();
            nhead_ = pre->n;
        }
    }
    SpillReader(const SpillReader&) = delete;
    SpillReader& operator=(const SpillReader&) = delete;
    ~SpillReader() {
        if (fd_ >= 0)
            ::close(fd_);
    }
    bool is_open() const { return fd_ >= 0; }
    // n bytes at offset `at` into dst; false on a short read.
    bool read(char* dst, std::size_t n, std::size_t at) const {
        if (at < nhead_) {
            const std::size_t k = std::min(n, nhead_ - at);
            std::memcpy(dst, head_ + at, k);
            dst += k;
            n -= k;
            at += k;
        }
        while (n > 0) {
            const ssize_t r = ::pread(fd_, dst, n, static_cast<off_t>(at));
            if (r < 0 && errno == EINTR)
                continue;
            if (r <= 0)
                return false;
            dst += r;
            n -= static_cast<std::size_t>(r);
            at += static_cast<std::size_t>(r);
        }
        return true;
    }
    // n values of the image from value v0 on into dst as doubles, the threads sharing the range.
    bool values(double* dst, std::size_t v0, std::size_t n, bool f32) const {
        const std::size_t vb = f32 ? sizeof(float) : sizeof(double);
        const long np = static_cast<long>((n + kImagePiece - 1) / kImagePiece);
        int bad = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(| : bad) if (np > 1)
        for (long i = 0; i < np; ++i) {
            const std::size_t a = static_cast<std::size_t>(i) * kImagePiece, m = std::min(kImagePiece, n - a);
            const std::size_t at = kImageHeadBytes + (v0 + a) * vb;
            if (!f32) {
                bad |= read(reinterpret_cast<char*>(dst + a), m * vb, at) ? 0 : 1;
                continue;
            }
            std::vector<float> t(m);
            if (!read(reinterpret_cast<char*>(t.data()), m * vb, at)) {
                bad = 1;
                continue;
            }
            for (std::size_t k = 0; k < m; ++k)
                dst[a + k] = t[k];
        }
        return bad == 0;
    }

private:
    int fd_ = -1;
    const char* head_ = nullptr;
    std::size_t nhead_ = 0;
};

// The head of an image spill: whether the file is one, then its value type and length.
struct ImageHead {
    bool image = false;
    bool f32 = false;
    std::size_t total = 0, keys = 0;
};
ImageHead image_head(const SpillReader& f, const std::string& p) {
    std::int64_t h[4] = {0, 0, 0, 0};
    std::int64_t first = 0;
    if (!f.read(reinterpret_cast<char*>(&first), sizeof first, 0))
        throw std::runtime_error("BlockPager: short read " + p);
    if (first != kImageHead)
        return {};
    if (!f.read(reinterpret_cast<char*>(h), sizeof h, 0))
        throw std::runtime_error("BlockPager: short read " + p);
    return {true, (h[1] & 1) != 0, static_cast<std::size_t>(h[2]), static_cast<std::size_t>(h[3])};
}

// The doubles and the members of the A/B classes that start `lay` (an image's layout ends there).
std::pair<std::size_t, std::size_t> ab_prefix(const StackLayout& lay) {
    std::size_t end = 0, keys = 0;
    for (const StackClass& c : lay.classes) {
        if (c.kind != OpKind::A && c.kind != OpKind::B)
            break;
        end = c.base + c.stride * c.members.size();
        keys += c.members.size();
    }
    return {end, keys};
}
} // namespace

AbImageKeys ab_image_keys(const StackLayout& lay) {
    AbImageKeys keys;
    for (const StackClass& c : lay.classes)
        for (const std::array<int, 2>& m : c.members)
            keys.push_back({c.kind, {m[0], m[1], c.s, c.t}});
    return keys;
}

void BlockPager::save_ab(char side, int idx, const AbOps& ops, bool append) const {
    const std::string p = path(ab_tag(side), idx);
    PagerFile fb(p, /*out=*/true, append);
    if (!fb.is_open())
        throw std::runtime_error("BlockPager: cannot write " + p);
    std::ostream os(&fb);
    const bool f32 = ab_fp32_.load(std::memory_order_relaxed);
    wr_raw<std::int64_t>(os, ab_segment_head(ops.size(), f32));
    for (const auto& kv : ops) {
        for (int e = 0; e < 5; ++e)
            wr_raw<std::int32_t>(os, kv.first[static_cast<std::size_t>(e)]);
        f32 ? write_bsop_f32(os, kv.second) : write_bsop(os, kv.second);
    }
    if (!os || !fb.finish())
        throw std::runtime_error("BlockPager: short write " + p);
    // the instance the spill belongs to: the identity its operators carry
    for (const auto& kv : ops)
        if (kv.second.id.named()) {
            std::lock_guard<std::mutex> lk(ids_mu_);
            ab_ids_[{side, idx}] = kv.second.id.get().blk;
            break;
        }
}

void BlockPager::save_ab_image(char side,
                               int idx,
                               const BlockId& blk,
                               const SpillImage& image,
                               std::size_t total) const {
    const std::string p = path(ab_tag(side), idx);
    PagerFile fb(p, /*out=*/true, /*append=*/false);
    if (!fb.is_open())
        throw std::runtime_error("BlockPager: cannot write " + p);
    std::ostream os(&fb);
    const bool f32 = ab_fp32_.load(std::memory_order_relaxed);
    std::size_t nkeys = 0;
    {
        std::lock_guard<std::mutex> lk(ids_mu_);
        const auto it = ab_img_.find({side, idx});
        nkeys = it != ab_img_.end() && it->second ? it->second->size() : 0;
    }
    wr_raw<std::int64_t>(os, kImageHead);
    wr_raw<std::int64_t>(os, f32 ? 1 : 0);
    wr_raw<std::int64_t>(os, static_cast<std::int64_t>(total));
    wr_raw<std::int64_t>(os, static_cast<std::int64_t>(nkeys));
    std::vector<float> f;
    for (std::size_t v = 0; v < total;) {
        const std::size_t c = v / image.chunk, o = v % image.chunk;
        const std::size_t n = std::min(image.chunk - o, total - v);
        const double* src = image.chunks[c] + o;
        if (f32) {
            f.assign(src, src + n);
            os.write(reinterpret_cast<const char*>(f.data()), static_cast<std::streamsize>(n * sizeof(float)));
        }
        else
            os.write(reinterpret_cast<const char*>(src), static_cast<std::streamsize>(n * sizeof(double)));
        v += n;
    }
    if (!os || !fb.finish())
        throw std::runtime_error("BlockPager: short write " + p);
    std::lock_guard<std::mutex> lk(ids_mu_);
    ab_ids_[{side, idx}] = blk;
}

void BlockPager::note_ab_image(char side, int idx, std::shared_ptr<const AbImageKeys> keys) const {
    std::lock_guard<std::mutex> lk(ids_mu_);
    if (keys)
        ab_img_[{side, idx}] = std::move(keys);
    else
        ab_img_.erase({side, idx});
}

std::shared_ptr<const AbImageKeys> BlockPager::ab_image_keys(char side, int idx) const {
    std::lock_guard<std::mutex> lk(ids_mu_);
    const auto it = ab_img_.find({side, idx});
    return it == ab_img_.end() ? nullptr : it->second;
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
    {
        // An image: each operator's blocks from its member slot in the image's layout.
        const SpillReader f(p, pre);
        if (!f.is_open())
            throw std::runtime_error("BlockPager: missing A/B spill " + p);
        const ImageHead h = image_head(f, p);
        if (h.image) {
            check_ab_owner(side, idx, b);
            const std::shared_ptr<const AbImageKeys> keys = ab_image_keys(side, idx);
            if (!keys)
                throw std::runtime_error("BlockPager: no layout recorded for the A/B image " + p);
            const StackLayout lay = stack_layout(symmetry_rules(sym_), b.secs, *keys);
            if (lay.total != h.total || keys->size() != h.keys)
                throw std::runtime_error("BlockPager: the A/B image " + p + " does not match its layout");
            const std::size_t ns = static_cast<std::size_t>(lay.nsec);
            const std::size_t vb = h.f32 ? sizeof(float) : sizeof(double);
            std::vector<float> t;
            for (const StackClass& c : lay.classes) {
                auto& store = c.kind == OpKind::A ? b.A : b.B;
                for (std::size_t m = 0; m < c.members.size(); ++m) {
                    const auto it = store.m.find({c.members[m][0], c.members[m][1], c.s, c.t});
                    if (it == store.m.end() || it->second.nblocks() == 0)
                        continue;
                    const BlockSparseOp& stub = it->second;
                    BlockSparseOp op;
                    op.bra = stub.bra;
                    op.ket = stub.ket;
                    op.blk.reserve(static_cast<std::size_t>(stub.nblocks()));
                    for (int x = 0; x < stub.nblocks(); ++x) {
                        const int bra = stub.bra[static_cast<std::size_t>(x)],
                                  ket = stub.ket[static_cast<std::size_t>(x)];
                        const long po = c.pair_off[static_cast<std::size_t>(bra) * ns + static_cast<std::size_t>(ket)];
                        if (po < 0)
                            throw std::runtime_error("BlockPager: A/B spill block outside the image layout");
                        DenseMatrix d(stub.brows(x), stub.bcols(x));
                        const std::size_t nel = d.data().size();
                        const std::size_t at =
                            kImageHeadBytes + (c.base + m * c.stride + static_cast<std::size_t>(po)) * vb;
                        bool ok = true;
                        if (h.f32) {
                            t.resize(nel);
                            ok = f.read(reinterpret_cast<char*>(t.data()), nel * vb, at);
                            std::copy(t.begin(), t.end(), d.data().begin());
                        }
                        else
                            ok = f.read(reinterpret_cast<char*>(d.data().data()), nel * vb, at);
                        if (!ok)
                            throw std::runtime_error("BlockPager: short read " + p);
                        op.blk.push_back(std::move(d));
                    }
                    op.id.set(stub.id.get()); // the stub's operator
                    it->second = std::move(op);
                }
            }
            b.ab_stub = false;
            return;
        }
    }
    PagerFile fb(p, pre);
    if (!fb.is_open())
        throw std::runtime_error("BlockPager: missing A/B spill " + p);
    std::istream is(&fb);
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
    b.ab_stub = false;
}

void BlockPager::load_ab_device(char side,
                                int idx,
                                RenormBlock& b,
                                GpuBondCtx& reg,
                                double* dev,
                                const StackLayout& lay,
                                std::size_t base,
                                const AbPrefix* pre) const {
    const std::string p = path(ab_tag(side), idx);
    {
        // An image: the whole of it to `base`, read in parallel into the two pinned buffers that take turns
        // going to the device.
        const SpillReader f(p, pre);
        if (!f.is_open())
            throw std::runtime_error("BlockPager: missing A/B spill " + p);
        const ImageHead h = image_head(f, p);
        if (h.image) {
            check_ab_owner(side, idx, b);
            const std::pair<std::size_t, std::size_t> ab = ab_prefix(lay);
            if (ab.first != h.total || ab.second != h.keys)
                throw std::runtime_error("BlockPager: the A/B image " + p + " does not start the hydration layout");
            const std::size_t cap = gpu_upload_stage_doubles();
            gpu_upload_stage_begin();
            int sb = 0;
            for (std::size_t v = 0; v < h.total; v += cap) {
                const std::size_t n = std::min(cap, h.total - v);
                double* stage = gpu_upload_stage(sb);
                if (!f.values(stage, v, n, h.f32))
                    throw std::runtime_error("BlockPager: short read " + p);
                CProfScope _u("ooc/ab-upload");
                gpu_upload_stage_issue(sb, dev + base + v, n);
                sb ^= 1;
            }
            CProfScope _u("ooc/ab-upload");
            gpu_upload_stage_drain();
            return;
        }
    }
    PagerFile fb(p, pre);
    if (!fb.is_open())
        throw std::runtime_error("BlockPager: missing A/B spill " + p);
    std::istream is(&fb);
    // The values are read straight into two pinned buffers that take turns going to the device:
    // no host operator is built, and the copies overlap the reads. A buffer holds a contiguous run
    // of the layout; a block larger than a buffer goes up on its own. Values already in memory (the
    // read-ahead prefix) are copied into a buffer by all threads together once the buffer is full.
    const std::size_t cap = gpu_upload_stage_doubles();
    gpu_upload_stage_begin();
    int sb = 0;
    double* stage = gpu_upload_stage(sb);
    std::size_t sfill = 0, sdev = base; // doubles in the current buffer / their device offset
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
            const bool is_a = fam == recipe_code(Fam::A);
            const auto& store = is_a ? b.A : b.B;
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
                const int bra = stub.bra[static_cast<std::size_t>(x)], ket = stub.ket[static_cast<std::size_t>(x)];
                const long off = lay.offset(is_a ? OpKind::A : OpKind::B, k, bra, ket);
                if (off < 0)
                    throw std::runtime_error("BlockPager: A/B spill block outside the stacked layout");
                const std::size_t dst = base + static_cast<std::size_t>(off);
                if (nel > cap) {
                    flush();
                    std::unique_ptr<double[]> tmp(new double[nel]);
                    read_values(in, tmp.get(), nel, f32);
                    CProfScope _u("ooc/ab-upload");
                    gpu_region_upload(dev + dst, tmp.get(), nel);
                }
                else {
                    if (sfill + nel > cap || (sfill > 0 && sdev + sfill != dst))
                        flush();
                    if (sfill == 0)
                        sdev = dst;
                    if (const char* src = fb.span(nel * value_bytes))
                        pend.push_back({src, sfill, nel, f32});
                    else
                        read_values(in, stage + sfill, nel, f32);
                    sfill += nel;
                }
                reg.register_resident(make_operand_id(op_id, bra, ket), dst);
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
}

void upload_ab_device(const RenormBlock& b,
                      GpuBondCtx& reg,
                      double* dev,
                      const StackLayout& lay,
                      std::size_t base,
                      bool ab,
                      bool cre) {
    CProfScope _u("ooc/ab-upload");
    struct Seg {
        std::size_t dst;
        const double* src;
        std::size_t n;
    };
    std::vector<Seg> segs;
    const auto take = [&](const BlockSparseOp& op, OpKind kind, const std::array<int, 4>& key) {
        for (int x = 0; x < op.nblocks(); ++x) {
            const std::size_t n = op.blk[static_cast<std::size_t>(x)].data().size();
            const long off =
                lay.offset(kind, key, op.bra[static_cast<std::size_t>(x)], op.ket[static_cast<std::size_t>(x)]);
            if (n == 0 || off < 0)
                continue; // empty, or an operator of another rank
            const std::size_t dst = base + static_cast<std::size_t>(off);
            segs.push_back({dst, op.blk[static_cast<std::size_t>(x)].data().data(), n});
            if (kind == OpKind::Cre) // the A/B resolve through the layout (GpuBondCtx::set_stack)
                reg.register_resident(operand_id(op, x), dst);
        }
    };
    if (ab)
        for (const auto* st : {&b.A, &b.B})
            for (const auto& kv : st->m)
                take(kv.second, st == &b.A ? OpKind::A : OpKind::B, kv.first);
    if (cre)
        for (std::size_t a = 0; a < b.cre.size() && a < b.e.orbs.size(); ++a)
            for (std::size_t sp = 0; sp < b.cre[a].size(); ++sp)
                take(b.cre[a][sp], OpKind::Cre, {b.e.orbs[a], 0, static_cast<int>(sp), 0});
    std::sort(segs.begin(), segs.end(), [](const Seg& p, const Seg& q) { return p.dst < q.dst; });
    // Runs of the layout fill a pinned buffer; a short gap between two blocks goes up as zeros.
    const std::size_t cap = gpu_upload_stage_doubles();
    const std::size_t gap_max = cap / 64;
    gpu_upload_stage_begin();
    int sb = 0;
    double* stage = gpu_upload_stage(sb);
    std::size_t sfill = 0, sdev = base;
    std::vector<std::pair<const Seg*, std::size_t>> pend; // a block and its buffer offset
    const auto flush = [&] {
        const long np = static_cast<long>(pend.size());
#pragma omp parallel for schedule(dynamic, 4) if (np > 8)
        for (long i = 0; i < np; ++i) {
            const auto& q = pend[static_cast<std::size_t>(i)];
            std::memcpy(stage + q.second, q.first->src, q.first->n * sizeof(double));
        }
        pend.clear();
        gpu_upload_stage_issue(sb, dev + sdev, sfill);
        sb ^= 1;
        stage = gpu_upload_stage(sb);
        sfill = 0;
    };
    for (const Seg& s : segs) {
        if (s.n > cap) {
            if (sfill > 0)
                flush();
            gpu_region_upload(dev + s.dst, s.src, s.n);
            continue;
        }
        std::size_t gap = sfill > 0 ? s.dst - (sdev + sfill) : 0;
        if (sfill > 0 && (gap > gap_max || sfill + gap + s.n > cap)) {
            flush();
            gap = 0;
        }
        if (sfill == 0)
            sdev = s.dst;
        std::fill(stage + sfill, stage + sfill + gap, 0.0);
        sfill += gap;
        pend.push_back({&s, sfill});
        sfill += s.n;
    }
    if (sfill > 0)
        flush();
    gpu_upload_stage_drain();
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
    ab_img_.erase({side, idx});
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
    // an image job: its operators, block and the host image (pinned, else the pageable fallback)
    bool image_job = false;
    std::size_t img_total = 0;
    BlockId img_blk;
    SpillImage img;
    std::vector<double> img_pageable;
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
                    const bool as_image = image_job;
                    const char sd = side;
                    const int ix = idx;
                    const bool app = append;
                    lk.unlock();
                    std::exception_ptr failed;
                    try {
                        if (as_image) {
                            gpu_image_wait(); // the image's download may still run
                            pager.save_ab_image(sd, ix, img_blk, img, img_total);
                        }
                        else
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
    impl_->image_job = false;
    impl_->job = std::move(ops);
    if (!append) // the file no longer holds an image
        impl_->pager.note_ab_image(side, idx, nullptr);
    impl_->busy = true;
    impl_->cv.notify_all();
}

const SpillImage& AbWriter::image(std::size_t n) {
    std::unique_lock<std::mutex> lk(impl_->mu);
    impl_->cv.wait(lk, [this] { return !impl_->busy; }); // the job in flight may read the image
    if (impl_->error)
        std::rethrow_exception(impl_->error);
    SpillImage& im = impl_->img;
    if (const std::vector<double*>* c = impl_->img_pageable.empty() ? gpu_spill_chunks(n) : nullptr) {
        im.chunks = *c;
        im.chunk = gpu_spill_chunk_doubles();
        im.pinned = true;
        return im;
    }
    // without pinned memory: one pageable buffer that only grows
    if (impl_->img_pageable.size() < n)
        impl_->img_pageable.resize(n);
    im.chunks = {impl_->img_pageable.data()};
    im.chunk = std::max<std::size_t>(impl_->img_pageable.size(), 1);
    im.pinned = false;
    return im;
}

void AbWriter::submit_image(char side,
                            int idx,
                            const BlockId& blk,
                            std::shared_ptr<const AbImageKeys> keys,
                            std::size_t total) {
    std::unique_lock<std::mutex> lk(impl_->mu);
    impl_->cv.wait(lk, [this] { return !impl_->busy; });
    if (impl_->error)
        std::rethrow_exception(impl_->error);
    impl_->pager.note_ab_image(side, idx, std::move(keys));
    impl_->side = side;
    impl_->idx = idx;
    impl_->append = false;
    impl_->image_job = true;
    impl_->img_total = total;
    impl_->img_blk = blk;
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
