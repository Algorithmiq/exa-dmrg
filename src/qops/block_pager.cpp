#include "qops/block_pager.hpp"

#include <unistd.h>  // getpid, gethostname

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>

#include "qops/serialize.hpp"

namespace dmrg {

namespace fs = std::filesystem;

std::string ooc_scratch_root() {
    if (const char* e = std::getenv("DMRG_QOPS_SCRATCH")) return e;
    if (const char* t = std::getenv("TMPDIR")) return t;
    return ".";
}

namespace {
// Unique per-instance scratch suffix "<host>_<pid>_<token>". pid alone is unique per NODE only —
// two processes on different nodes sharing a scratch root (e.g. MPI ranks with a shared-FS
// TMPDIR) would land in the same directory, and ~BlockPager's remove_all would delete the other
// process's live scratch. The hostname separates nodes; the random token separates this run from
// a crashed run's leftovers under a recycled pid (which has() would otherwise trust as
// well-formed warm-starts).
std::string unique_scratch_suffix() {
    char host[64] = {};
    if (gethostname(host, sizeof(host) - 1) != 0 || host[0] == '\0') std::snprintf(host, sizeof(host), "localhost");
    for (char* c = host; *c; ++c)
        if (*c == '/' || *c == '\\' || *c == ':') *c = '_';  // keep the suffix path-safe
    std::random_device rd;  // non-deterministic; independent of the run's (seeded) RNG use
    char buf[128];
    std::snprintf(buf, sizeof(buf), "%s_%ld_%08x", host, static_cast<long>(getpid()), rd());
    return buf;
}
}  // namespace

BlockPager::BlockPager(const std::string& scratch_root) {
    dir_ = (fs::path(scratch_root) / ("qops_ooc_" + unique_scratch_suffix())).string();
    std::error_code ec;
    fs::create_directories(dir_, ec);
    if (ec)
        throw std::runtime_error("BlockPager: cannot create scratch dir '" + dir_ +
                                 "': " + ec.message());
}

BlockPager::~BlockPager() {
    std::error_code ec;
    fs::remove_all(dir_, ec);  // best-effort cleanup on teardown; ignore errors
}

std::string BlockPager::path(char side, int idx) const {
    return path(std::string("blk_") + side, idx);
}

std::string BlockPager::path(const std::string& tag, int idx) const {
    return (fs::path(dir_) / (tag + "_" + std::to_string(idx) + ".bin")).string();
}

bool BlockPager::has(const std::string& tag, int idx) const {
    std::error_code ec;
    return fs::exists(path(tag, idx), ec);
}

namespace {
// Shared open/write/throw and open/read boilerplate of the typed save/load pairs below.
template <class Writer>
void save_file(const std::string& p, const char* what, Writer&& write) {
    std::ofstream os(p, std::ios::binary | std::ios::trunc);
    if (!os) throw std::runtime_error(std::string(what) + ": cannot open '" + p + "'");
    write(os);
    if (!os) throw std::runtime_error(std::string(what) + ": write failed for '" + p + "'");
}
template <class Reader>
auto load_file(const std::string& p, const char* what, Reader&& read) {
    std::ifstream is(p, std::ios::binary);
    if (!is) throw std::runtime_error(std::string(what) + ": cannot open '" + p + "'");
    return read(is);
}
}  // namespace

void BlockPager::save(char side, int idx, const RenormBlock& b) const {
    save_file(path(side, idx), "BlockPager::save", [&](std::ostream& os) { write_renorm_block(os, b); });
}
RenormBlock BlockPager::load(char side, int idx) const {
    return load_file(path(side, idx), "BlockPager::load", [](std::istream& is) { return read_renorm_block(is); });
}

void BlockPager::save_blockc(const std::string& tag, int idx, const BlockC& c) const {
    save_file(path(tag, idx), "BlockPager::save_blockc", [&](std::ostream& os) { write_blockc(os, c); });
}
BlockC BlockPager::load_blockc(const std::string& tag, int idx) const {
    return load_file(path(tag, idx), "BlockPager::load_blockc", [](std::istream& is) { return read_blockc(is); });
}

void BlockPager::save_dotvec(const std::string& tag, int idx, const DotBlockVec& v) const {
    save_file(path(tag, idx), "BlockPager::save_dotvec", [&](std::ostream& os) { write_dotblockvec(os, v); });
}
DotBlockVec BlockPager::load_dotvec(const std::string& tag, int idx) const {
    return load_file(path(tag, idx), "BlockPager::load_dotvec", [](std::istream& is) { return read_dotblockvec(is); });
}

}  // namespace dmrg
