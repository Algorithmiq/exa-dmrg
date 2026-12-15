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

// Gates of the operator and isometry placement: each gate on against off, in 1D, with every comp-S key
// split into parts, on the 2D grid with the comp-S by columns (with and without the split) and with the
// matvec by cells. Lossless (H4, every bond untruncated) the energies agree with the gate off to
// roundoff and with FCI; through truncating sweeps (N2 at M = 160) the final energies agree to tol and
// every sweep energy to band. At one rank a gate changes nothing, bit for bit.
//   s_repl_by_key: the S contributions of the identity and parity formed by their key's owner.
//   iso_owned: the isometries kept by their decimation owners. The readers gather what they read, so
//     the run is bit for bit the gate off, also out of core and with checkpoints, whose files are
//     byte for byte those of the gate off.
//   grow_panels: the growth by panels of kept sectors, alone and with the isometries kept by their
//     owners (each rank then gathers the isometry blocks its panel reads).
//   s_rows: with the growth by panels, the grown S kept by the rows of the panels, its term in the
//     matvec's comp-S sent by the rows' holders; also out of core, where the blocks page with the holders
//     of their rows.
//   dotext_cells: the blocks the matvec forms hold and form only the rows their terms read (by cells,
//     the rows of the rank's column); also in row boxes (one panel each way on two columns: a slot per column;
//     two each way on four), alone and with cd_fine: every column forms its part of its panel's rows of the
//     formed blocks of its grid row, and the row exchanges them (some rank receives rows of its blocks).
//   cd_rows: with the growth by panels and s_rows, the grown cre kept by the same rows, every reader taking
//     a block from the holder of its rows: bit for bit the run without it, with the cre/des in one region,
//     streamed, and with dotext_cells; also out of core.
//   h_sum: H summed before projecting, its factors completed by pieces of rows above one rank; it reorders
//     the sums at one rank too, so it agrees to roundoff there; also out of core.
//   s_rows by tiles: without the growth by panels, the grown S held as the row tiles of its S′ parts (one
//     tile per key without the split), alone and with h_sum; also out of core.
//   h_sum by columns: the factors formed and completed by the grid's columns, every source untransposed
//     and each factor projected with its transpose; alone, with S and cre by tiles (the new site's S from
//     the tiles' windows) and with every S key in four tiles; also out of core.
//   cd_rows by tiles: with s_rows by tiles, the grown cre held as row tiles too: bit for bit the run without
//     it, with the cre/des in one region, streamed, streamed with every key over every rank (s_split_parts 4),
//     with dotext_cells (under cells the stream brings each column its windows), with h_sum; also out of core.
//   grow_box: the factors of a group's keys projected by its box (row panels by column windows) with
//     pieces of the isometry: two ranks by rows and by columns, four (2 x 2 at four ranks), four with
//     the box or none picked per projection (also with the isometries kept by their owners, gathered
//     where there is no box), with the isometries kept by their owners (pieces from the owners; also out
//     of core), with h_sum and s_rows by tiles (4 x 1), and with h_sum, s_rows and cd_rows by tiles (2 x 2;
//     also out of core and with the noise). One rank has no box: bit for bit the gate off.
// The gates of row-held S and cre also run with the perturbative noise (the first two sweeps), where the
// row-held cre are read whole on their owners: bit for bit as without the noise.
//
// Usage: test_compop_ops_split <fcidump> <fci_energy> [<second fcidump>]
// OPS_SPLIT_GATES: the names of the gates to run, separated by ';' (unset: every gate).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <string>
#include <vector>

#include "compop/backend/gpu_runtime.hpp"
#include "compop/comm/mpi.hpp"
#include "compop/core/fcidump.hpp"
#include "compop/sweep/driver.hpp"
#include "compop/util/lawcount.hpp"

using namespace compop;

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  rank %d FAIL: %s\n", compop_mpi().rank, what.c_str());
        ++g_fail;
    }
}

struct Setup {
    const char* name;
    int dist2d = 0, cols = 0, comps = 0, s_split = -1;
    bool ooc = false;   // out of core, with checkpoints
    bool noise = false; // the perturbative noise in the first sweeps
};

// A gate: its name, how it turns the configuration on, whether the run stays bit for bit, and
// whether it also runs out of core (its checkpoints compared byte for byte when bit for bit).
struct Gate {
    const char* name;
    std::function<void(Config&)> on;
    bool bitwise = false;
    bool ooc = false;
    // a gate earlier in the list whose run this one equals bit for bit
    const char* bitwise_to = nullptr;
    // the gate reorders sums at one rank too
    bool reorders = false;
    // it also runs with the perturbative noise
    bool noise = false;
};

// The row boxes of the setups by cells, with the reach form: one panel each way (a slot per column) on two columns,
// two panels each way on four.
void in_boxes(Config& c) {
    if (c.dist2d != 2)
        return;
    c.mv_reach = 1;
    c.mv_box_k = c.dist2d_cols % 4 == 0 ? 2 : 1;
    c.mv_box_j = c.mv_box_k;
    c.law_report = 1;
}

// The scratch and checkpoint directories of a run, the same on every rank of this node.
std::string run_dir(const char* what) {
    const char* base = std::getenv("COMPOP_SCRATCH");
    return (std::filesystem::path(base ? base : ".") / ("ops_split_" + std::string(what))).string();
}

RunResult solve(const FCIDUMP& fd, int max_bond, const Setup& s, const Gate* gate) {
    RunOptions o = RunOptions::from_env();
    o.gpu = true;
    if (s.noise)
        o.noise = {1e-4, 1e-5};
    if (s.ooc) {
        o.ooc = true;
        o.scratch_dir = run_dir(gate ? "scratch_on" : "scratch_off");
        o.checkpoint_dir = run_dir(gate ? "ckpt_on" : "ckpt_off");
    }
    o.cfg.dist2d = s.dist2d;
    o.cfg.dist2d_cols = s.cols;
    o.cfg.dist2d_comps = s.comps;
    o.cfg.s_device_reduce = true; // the device-region comp-S, also without a device transport
    if (s.s_split >= 0) {
        o.cfg.s_split = s.s_split;
        o.cfg.s_split_parts = 4;
    }
    if (gate)
        gate->on(o.cfg);
    return run_dmrg(fd, fd.nelec, fd.ms2, max_bond, 4, o);
}

// Every setup at this rank count, its run with the gates off once, then each gate against it.
void compare(const FCIDUMP& fd,
             int max_bond,
             double tol,
             double band,
             const std::vector<Gate>& gates,
             const char* what) {
    const int np = compop_mpi().size;
    std::vector<Setup> setups = {{"1D"}};
    if (np > 1) {
        setups.push_back({"1D, every key split", 0, 0, 0, 2});
        if (np % 2 == 0) {
            setups.push_back({"2D two columns, comp-S by columns", 1, 2, 1});
            setups.push_back({"2D two columns, comp-S by columns, every key split", 1, 2, 1, 2});
            setups.push_back({"2D cells, two columns", 2, 2, 0});
            setups.push_back({"2D cells, two columns, comp-S by columns", 2, 2, 1});
        }
        if (np % 4 == 0)
            setups.push_back({"2D cells, four columns, comp-S by columns", 2, 4, 1});
        setups.push_back({"1D, out of core, checkpoints", 0, 0, 0, -1, true}); // the bit-for-bit gates
    }
    setups.push_back({"1D, noise", 0, 0, 0, -1, false, true});
    for (const Setup& s : setups) {
        const RunResult ref = solve(fd, max_bond, s, nullptr);
        std::map<std::string, RunResult> got; // this setup's runs by gate
        for (const Gate& gate : gates) {
            if ((s.ooc && !gate.bitwise && !gate.ooc) || (s.noise && !gate.noise))
                continue;
            const std::string tag = std::string(what) + ", " + gate.name + ", " + s.name;
            law_counts_clear();
            const RunResult r = solve(fd, max_bond, s, &gate);
            if (std::string(gate.name).find("cd_fine") != std::string::npos && s.dist2d == 2 && np > 1) {
                // the fine forming ran: some rank received rows of its formed blocks from another
                double in = 0.0;
                for (const LawCount& c : law_counts())
                    if (c.item == "cd/regroup")
                        in += c.v;
                int any = in > 0.0 ? 1 : 0;
                compop_allreduce_max(any);
                check(any == 1, tag + ": no formed rows regrouped");
            }
            law_counts_clear();
            check(r.sweep_energies.size() == ref.sweep_energies.size(), tag + ": sweep count");
            double de = 0.0;
            for (std::size_t i = 0; i < r.sweep_energies.size() && i < ref.sweep_energies.size(); ++i)
                de = std::max(de, std::fabs(r.sweep_energies[i] - ref.sweep_energies[i]));
            const double d_final = std::fabs(r.energy - ref.energy);
            check(d_final <= tol, tag + ": the energy differs by " + std::to_string(d_final));
            check(de <= band, tag + ": a sweep energy differs by " + std::to_string(de));
            if ((np == 1 && !gate.reorders) || gate.bitwise)
                check(r.sweep_energies == ref.sweep_energies && r.discarded == ref.discarded,
                      tag + ": not bit for bit the gate off");
            if (gate.bitwise_to) {
                const auto it = got.find(gate.bitwise_to);
                if (it != got.end())
                    check(r.sweep_energies == it->second.sweep_energies && r.discarded == it->second.discarded,
                          tag + ": not bit for bit " + gate.bitwise_to);
            }
            got.emplace(gate.name, r);
            if (s.ooc && gate.bitwise && compop_mpi().root()) { // the checkpoints' site files, byte for byte
                namespace fs = std::filesystem;
                int files = 0, differ = 0;
                std::error_code ec;
                for (fs::directory_iterator it(run_dir("ckpt_off"), ec), end; !ec && it != end; ++it) {
                    const fs::path other = fs::path(run_dir("ckpt_on")) / it->path().filename();
                    std::ifstream a(it->path(), std::ios::binary), b(other, std::ios::binary);
                    const std::string x((std::istreambuf_iterator<char>(a)), std::istreambuf_iterator<char>());
                    const std::string y((std::istreambuf_iterator<char>(b)), std::istreambuf_iterator<char>());
                    ++files;
                    if (!b || x != y) {
                        ++differ;
                        std::printf("  checkpoint file differs: %s\n", it->path().filename().c_str());
                    }
                }
                check(
                    files > 0 && differ == 0,
                    tag + ": " + std::to_string(differ) + " of " + std::to_string(files) + " checkpoint files differ");
            }
            if (compop_mpi().root())
                std::printf("  %s: %.12f (dE %.1e, max |dE| over the sweeps %.1e)\n",
                            tag.c_str(),
                            r.energy,
                            d_final,
                            de);
            std::fflush(stdout);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: %s <fcidump> <fci> [<second fcidump>]\n", argv[0]);
        return 2;
    }
    if (!gpu_available()) {
        std::printf("SKIP: test_compop_ops_split (no CUDA device)\n");
        return 0;
    }
    const FCIDUMP fd = read_fcidump(argv[1]);
    const double fci = std::atof(argv[2]);
    std::vector<Gate> gates = {
        {"s_repl_by_key", [](Config& c) { c.s_repl_by_key = 1; }},
        {"iso_owned", [](Config& c) { c.iso_owned = 1; }, true},
        {"grow_panels", [](Config& c) { c.grow_panels = 1; }},
        {"grow_panels and iso_owned",
         [](Config& c) {
             c.grow_panels = 1;
             c.iso_owned = 1;
         }},
        {"grow_panels and s_rows",
         [](Config& c) {
             c.grow_panels = 1;
             c.s_rows = 1;
         },
         false,
         true,
         nullptr,
         false,
         true},
        {"grow_panels, s_rows and iso_owned",
         [](Config& c) {
             c.grow_panels = 1;
             c.s_rows = 1;
             c.iso_owned = 1;
         }},
        {"dotext_cells", [](Config& c) { c.dotext_cells = 1; }},
        {"grow_panels, s_rows and cd_rows",
         [](Config& c) {
             c.grow_panels = 1;
             c.s_rows = 1;
             c.cd_rows = 1;
         },
         false,
         true,
         "grow_panels and s_rows",
         false,
         true},
        {"grow_panels and s_rows, streamed",
         [](Config& c) {
             c.grow_panels = 1;
             c.s_rows = 1;
             c.cd_stream = 1;
         }},
        {"grow_panels, s_rows and cd_rows, streamed",
         [](Config& c) {
             c.grow_panels = 1;
             c.s_rows = 1;
             c.cd_rows = 1;
             c.cd_stream = 1;
         },
         false,
         false,
         "grow_panels and s_rows, streamed"},
        {"dotext_cells, grow_panels and s_rows",
         [](Config& c) {
             c.dotext_cells = 1;
             c.grow_panels = 1;
             c.s_rows = 1;
         }},
        {"dotext_cells, grow_panels, s_rows and cd_rows",
         [](Config& c) {
             c.dotext_cells = 1;
             c.grow_panels = 1;
             c.s_rows = 1;
             c.cd_rows = 1;
         },
         false,
         false,
         "dotext_cells, grow_panels and s_rows"},
        {"dotext_cells in boxes",
         [](Config& c) {
             c.dotext_cells = 1;
             in_boxes(c);
         }},
        {"dotext_cells and cd_fine in boxes",
         [](Config& c) {
             c.dotext_cells = 1;
             c.cd_fine = 1;
             in_boxes(c);
         }},
        {"h_sum", [](Config& c) { c.h_sum = 1; }, false, true, nullptr, true},
        {"h_sum by columns",
         [](Config& c) {
             c.h_sum = 1;
             c.h_cols = 1;
         },
         false,
         true,
         nullptr,
         true},
        {"s_rows by tiles", [](Config& c) { c.s_rows = 1; }, false, true, nullptr, false, true},
        {"h_sum and s_rows by tiles",
         [](Config& c) {
             c.h_sum = 1;
             c.s_rows = 1;
         },
         false,
         true,
         nullptr,
         true},
        {"s_rows and cd_rows by tiles",
         [](Config& c) {
             c.s_rows = 1;
             c.cd_rows = 1;
         },
         false,
         true,
         "s_rows by tiles",
         false,
         true},
        {"h_sum, s_rows and cd_rows by tiles",
         [](Config& c) {
             c.h_sum = 1;
             c.s_rows = 1;
             c.cd_rows = 1;
         },
         false,
         true,
         "h_sum and s_rows by tiles",
         true},
        {"h_sum by columns, s_rows and cd_rows by tiles",
         [](Config& c) {
             c.h_sum = 1;
             c.h_cols = 1;
             c.s_rows = 1;
             c.cd_rows = 1;
         },
         false,
         true,
         nullptr,
         true,
         true},
        {"h_sum by columns and s_rows by tiles in four parts",
         [](Config& c) {
             c.h_sum = 1;
             c.h_cols = 1;
             c.s_rows = 1;
             c.s_split_parts = 4;
         },
         false,
         false,
         nullptr,
         true},
        {"s_rows by tiles, streamed",
         [](Config& c) {
             c.s_rows = 1;
             c.cd_stream = 1;
         }},
        {"s_rows and cd_rows by tiles, streamed",
         [](Config& c) {
             c.s_rows = 1;
             c.cd_rows = 1;
             c.cd_stream = 1;
         },
         false,
         false,
         "s_rows by tiles, streamed"},
        {"s_rows by tiles in four parts, streamed",
         [](Config& c) {
             c.s_rows = 1;
             c.s_split_parts = 4;
             c.cd_stream = 1;
         },
         false,
         true,
         nullptr,
         false,
         true},
        {"s_rows and cd_rows by tiles in four parts, streamed",
         [](Config& c) {
             c.s_rows = 1;
             c.cd_rows = 1;
             c.s_split_parts = 4;
             c.cd_stream = 1;
         },
         false,
         true,
         "s_rows by tiles in four parts, streamed",
         false,
         true},
        {"dotext_cells and s_rows by tiles in four parts",
         [](Config& c) {
             c.dotext_cells = 1;
             c.s_rows = 1;
             c.s_split_parts = 4;
         }},
        {"dotext_cells, s_rows and cd_rows by tiles in four parts",
         [](Config& c) {
             c.dotext_cells = 1;
             c.s_rows = 1;
             c.cd_rows = 1;
             c.s_split_parts = 4;
         },
         false,
         false,
         "dotext_cells and s_rows by tiles in four parts"},
        {"grow_box 2 by rows",
         [](Config& c) {
             c.grow_box = 2;
             c.grow_box_cols = 1;
         }},
        {"grow_box 2 by columns",
         [](Config& c) {
             c.grow_box = 2;
             c.grow_box_cols = 2;
         }},
        {"grow_box 4",
         [](Config& c) {
             c.grow_box = 4;
             c.grow_box_cols = 2;
         }},
        {"grow_box 4, box picked", [](Config& c) { c.grow_box = 4; }},
        {"grow_box 4 and iso_owned",
         [](Config& c) {
             c.grow_box = 4;
             c.grow_box_cols = 2;
             c.iso_owned = 1;
         },
         false,
         true},
        {"grow_box 4, box picked, and iso_owned",
         [](Config& c) {
             c.grow_box = 4;
             c.iso_owned = 1;
         }},
        {"grow_box 4, h_sum and s_rows by tiles",
         [](Config& c) {
             c.grow_box = 4;
             c.grow_box_cols = 1;
             c.h_sum = 1;
             c.s_rows = 1;
         },
         false,
         false,
         nullptr,
         true},
        {"grow_box 4, h_sum, s_rows and cd_rows by tiles",
         [](Config& c) {
             c.grow_box = 4;
             c.grow_box_cols = 2;
             c.h_sum = 1;
             c.s_rows = 1;
             c.cd_rows = 1;
         },
         false,
         true,
         nullptr,
         true,
         true},
    };
    if (const char* only = std::getenv("OPS_SPLIT_GATES")) {
        const std::string list = std::string(";") + only + ";";
        gates.erase(std::remove_if(
                        gates.begin(),
                        gates.end(),
                        [&](const Gate& g) { return list.find(std::string(";") + g.name + ";") == std::string::npos; }),
                    gates.end());
    }
    for (const Gate& g : gates) {
        const RunResult lossless = solve(fd, 64, Setup{"1D"}, &g);
        check(std::fabs(lossless.energy - fci) < 1e-9,
              std::string(g.name) + ": the lossless energy: " + std::to_string(lossless.energy - fci));
    }
    compare(fd, 64, 1e-12, 1e-12, gates, "lossless");
    if (argc > 3) {
        const FCIDUMP tr = read_fcidump(argv[3]);
        compare(tr, 160, 1e-8, 1e-3, gates, "N2 M=160");
    }
    int fail = g_fail;
    compop_allreduce_max(fail);
    if (compop_mpi().root())
        std::printf("%s\n", fail ? "FAIL" : "PASS");
    return fail ? 1 : 0;
}
