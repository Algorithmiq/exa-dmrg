#include "qops/block_pager.hpp"

#include <unistd.h>  // getpid

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#include "qops/serialize.hpp"

namespace dmrg {

namespace fs = std::filesystem;

std::string ooc_scratch_root() {
    if (const char* e = std::getenv("DMRG_QOPS_SCRATCH")) return e;
    if (const char* t = std::getenv("TMPDIR")) return t;
    return ".";
}

BlockPager::BlockPager(const std::string& scratch_root) {
    dir_ = (fs::path(scratch_root) / ("qops_ooc_" + std::to_string(getpid()))).string();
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
    return (fs::path(dir_) / (std::string("blk_") + side + "_" + std::to_string(idx) + ".bin"))
        .string();
}

std::string BlockPager::path(const std::string& tag, int idx) const {
    return (fs::path(dir_) / (tag + "_" + std::to_string(idx) + ".bin")).string();
}

bool BlockPager::has(const std::string& tag, int idx) const {
    std::error_code ec;
    return fs::exists(path(tag, idx), ec);
}

void BlockPager::save(char side, int idx, const RenormBlock& b) const {
    const std::string p = path(side, idx);
    std::ofstream os(p, std::ios::binary | std::ios::trunc);
    if (!os) throw std::runtime_error("BlockPager::save: cannot open '" + p + "'");
    write_renorm_block(os, b);
    if (!os) throw std::runtime_error("BlockPager::save: write failed for '" + p + "'");
}

RenormBlock BlockPager::load(char side, int idx) const {
    const std::string p = path(side, idx);
    std::ifstream is(p, std::ios::binary);
    if (!is) throw std::runtime_error("BlockPager::load: cannot open '" + p + "'");
    return read_renorm_block(is);
}

void BlockPager::save_blockc(const std::string& tag, int idx, const BlockC& c) const {
    const std::string p = path(tag, idx);
    std::ofstream os(p, std::ios::binary | std::ios::trunc);
    if (!os) throw std::runtime_error("BlockPager::save_blockc: cannot open '" + p + "'");
    write_blockc(os, c);
    if (!os) throw std::runtime_error("BlockPager::save_blockc: write failed for '" + p + "'");
}
BlockC BlockPager::load_blockc(const std::string& tag, int idx) const {
    const std::string p = path(tag, idx);
    std::ifstream is(p, std::ios::binary);
    if (!is) throw std::runtime_error("BlockPager::load_blockc: cannot open '" + p + "'");
    return read_blockc(is);
}

void BlockPager::save_dotvec(const std::string& tag, int idx, const DotBlockVec& v) const {
    const std::string p = path(tag, idx);
    std::ofstream os(p, std::ios::binary | std::ios::trunc);
    if (!os) throw std::runtime_error("BlockPager::save_dotvec: cannot open '" + p + "'");
    write_dotblockvec(os, v);
    if (!os) throw std::runtime_error("BlockPager::save_dotvec: write failed for '" + p + "'");
}
DotBlockVec BlockPager::load_dotvec(const std::string& tag, int idx) const {
    const std::string p = path(tag, idx);
    std::ifstream is(p, std::ios::binary);
    if (!is) throw std::runtime_error("BlockPager::load_dotvec: cannot open '" + p + "'");
    return read_dotblockvec(is);
}

}  // namespace dmrg
