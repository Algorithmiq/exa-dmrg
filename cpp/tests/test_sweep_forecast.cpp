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

// The [mem-plan] lines of a sweep forecast on hand-made rows, without a device: the table only at
// profiling level 2, a self-contained warning per bond that fits in no mode at every level, rooms
// of 0 left out, and the stop of plan_strict = 1 on every rank and at every level, after the
// warnings.

#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "compop/sweep/sweep_forecast.hpp"

using namespace compop;

namespace {

constexpr std::size_t kGiB = std::size_t{1} << 30;

// device room 45.0 GiB (50 free less 10 %, at least 2 GiB), host room 450.0 GiB (500 less 10 %)
SweepForecastIn forecast_in(std::size_t device_free = 50 * kGiB, std::size_t host = 500 * kGiB) {
    SweepForecastIn in;
    in.cap.device_free = device_free;
    in.cap.host = host;
    return in;
}

BondFit row(int b, bool fwd, std::size_t device, std::size_t host, BondMode mode, bool fits) {
    BondFit r;
    r.b = b;
    r.fwd = fwd;
    r.resident = device;
    r.device = device;
    r.host = host;
    r.mode = mode;
    r.fits = fits;
    return r;
}

struct Report {
    std::string text;
    int misfit = -1;
    bool threw = false;
};

// report_forecast's output, through a temporary file.
Report report(const std::vector<BondFit>& rows, const SweepForecastIn& in, int strict, bool root, bool all) {
    Report rep;
    std::FILE* f = std::tmpfile();
    REQUIRE(f != nullptr);
    try {
        rep.misfit = report_forecast(rows, in, strict, root, all, f);
    }
    catch (const std::runtime_error&) {
        rep.threw = true;
    }
    std::rewind(f);
    char buf[512];
    while (std::fgets(buf, sizeof buf, f) != nullptr)
        rep.text += buf;
    std::fclose(f);
    return rep;
}

bool has(const std::string& text, const std::string& part) {
    return text.find(part) != std::string::npos;
}

int count(const std::string& text, const std::string& part) {
    int n = 0;
    for (std::size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + 1))
        ++n;
    return n;
}

const std::string kHeader = "[mem-plan] device room";
const std::string kSummary = "bonds · ";
const std::string kWarning = "fits in no memory mode · device";
const std::string kCount = "bonds fit in no memory mode (COMPOP_PLAN_STRICT=1 stops here)";

} // namespace

TEST_CASE("the forecast table is printed only at profiling level 2") {
    const SweepForecastIn in = forecast_in();
    const std::vector<BondFit> rows = {row(0, true, 10 * kGiB, 20 * kGiB, BondMode::Resident, true),
                                       row(1, true, 30 * kGiB, 20 * kGiB, BondMode::Rolling, true)};
    const Report quiet = report(rows, in, 0, true, false);
    CHECK(quiet.misfit == 0);
    CHECK(quiet.text.empty());
    const Report loud = report(rows, in, 0, true, true);
    CAPTURE(loud.text);
    CHECK(loud.misfit == 0);
    CHECK(has(loud.text, kHeader + " 45.0 GiB (free 50.0 less the margin) · host room 450.0 GiB per rank"));
    CHECK(has(loud.text, "[mem-plan]   fwd b=0  "));
    CHECK(has(loud.text, "[mem-plan]   fwd b=1  "));
    CHECK(has(loud.text, "[mem-plan] 2 bonds · 1 need a mode beyond resident · 0 fit in none"));
    CHECK_FALSE(has(loud.text, "warning"));
}

TEST_CASE("bonds that fit in no memory mode are warned about at every level") {
    const SweepForecastIn in = forecast_in();
    const std::vector<BondFit> rows = {row(3, true, 10 * kGiB, 20 * kGiB, BondMode::Resident, true),
                                       row(12, true, 52 * kGiB, 30 * kGiB, BondMode::AbHost, false),
                                       row(7, false, 44 * kGiB, 10 * kGiB, BondMode::AbHost, false)};
    const bool all = GENERATE(false, true);
    const Report rep = report(rows, in, 0, true, all);
    CAPTURE(all, rep.text);
    CHECK(rep.misfit == 2);
    CHECK_FALSE(rep.threw);
    CHECK(has(rep.text,
              "[mem-plan] warning: fwd b=12 fits in no memory mode · device 52.00 GiB of 45.0 · host 30.00 GiB "
              "of 450.0\n"));
    CHECK(has(rep.text,
              "[mem-plan] warning: bwd b=7 fits in no memory mode · device 44.00 GiB of 45.0 · host 10.00 GiB of "
              "450.0\n"));
    CHECK(count(rep.text, kWarning) == 2);
    CHECK(has(rep.text, "[mem-plan] warning: 2 " + kCount));
    CHECK(has(rep.text, kHeader) == all);
    CHECK(has(rep.text, kSummary) == all);
    CHECK(has(rep.text, "DOES NOT FIT") == all);
    // the count comes last
    CHECK(rep.text.rfind(kCount) > rep.text.rfind(kWarning));
}

TEST_CASE("only root prints the forecast") {
    const SweepForecastIn in = forecast_in();
    const std::vector<BondFit> rows = {row(12, true, 52 * kGiB, 30 * kGiB, BondMode::AbHost, false),
                                       row(7, false, 44 * kGiB, 10 * kGiB, BondMode::AbHost, false)};
    const Report other = report(rows, in, 0, false, true);
    CHECK(other.misfit == 2);
    CHECK(other.text.empty());
}

TEST_CASE("a warning names the host memory when that is the cause") {
    const SweepForecastIn in = forecast_in();
    const std::vector<BondFit> rows = {row(5, true, 8 * kGiB, 600 * kGiB, BondMode::AbHost, false)};
    const std::string w = misfit_warnings(rows, in);
    CHECK(w
          == "[mem-plan] warning: fwd b=5 fits in no memory mode · device 8.00 GiB of 45.0 · host 600.00 GiB of "
             "450.0\n");
}

TEST_CASE("the warnings leave out a room of 0") {
    const std::vector<BondFit> rows = {row(2, true, 8 * kGiB, 600 * kGiB, BondMode::AbHost, false)};
    // 1 GiB free is less than the 2 GiB margin: no device room
    CHECK(misfit_warnings(rows, forecast_in(kGiB))
          == "[mem-plan] warning: fwd b=2 fits in no memory mode · device 8.00 GiB · host 600.00 GiB of 450.0\n");
    CHECK(misfit_warnings(rows, forecast_in(50 * kGiB, 0))
          == "[mem-plan] warning: fwd b=2 fits in no memory mode · device 8.00 GiB of 45.0 · host 600.00 GiB\n");
    CHECK_FALSE(has(misfit_warnings(rows, forecast_in(0, 0)), " of "));
}

TEST_CASE("a forecast without bonds has no warnings and no stop") {
    const SweepForecastIn in = forecast_in();
    CHECK(misfit_warnings({}, in).empty());
    const int strict = GENERATE(0, 1);
    CAPTURE(strict);
    const Report quiet = report({}, in, strict, true, false);
    CHECK(quiet.misfit == 0);
    CHECK_FALSE(quiet.threw);
    CHECK(quiet.text.empty());
    const Report loud = report({}, in, strict, true, true);
    CAPTURE(loud.text);
    CHECK_FALSE(loud.threw);
    CHECK(has(loud.text, "[mem-plan] 0 bonds · "));
    CHECK_FALSE(has(loud.text, "warning"));
}

TEST_CASE("plan_strict stops on every rank and at every level after the warnings") {
    const SweepForecastIn in = forecast_in();
    const std::vector<BondFit> rows = {row(12, true, 52 * kGiB, 30 * kGiB, BondMode::AbHost, false)};
    const bool root = GENERATE(false, true);
    const bool all = GENERATE(false, true);
    const Report rep = report(rows, in, 1, root, all);
    CAPTURE(root, all, rep.text);
    CHECK(rep.threw);
    CHECK(has(rep.text, "[mem-plan] warning: fwd b=12 fits in no memory mode") == root);
    CHECK_FALSE(has(rep.text, kCount));
    CHECK(has(rep.text, kHeader) == (root && all));
}

TEST_CASE("plan_strict does not stop when every bond fits") {
    const SweepForecastIn in = forecast_in();
    const std::vector<BondFit> fit = {row(0, true, 10 * kGiB, 20 * kGiB, BondMode::Resident, true)};
    CHECK_FALSE(report(fit, in, 1, true, false).threw);
}
