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

// The fatal-signal report: a process that installed the handler twice (one run after another)
// prints one report on a fault and dies with the signal.

#include <signal.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstddef>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "compop/util/rssmark.hpp"

using namespace compop;

TEST_CASE("a fault prints one report and kills the process by its signal") {
    int fd[2];
    REQUIRE(pipe(fd) == 0);
    const pid_t pid = fork();
    REQUIRE(pid >= 0);
    if (pid == 0) {
        close(fd[0]);
        dup2(fd[1], 2);
        struct rlimit no_core = {0, 0};
        setrlimit(RLIMIT_CORE, &no_core);
        alarm(20);
        // the default actions of a fresh process, not the fatal-signal handlers of Catch2
        signal(SIGSEGV, SIG_DFL);
        signal(SIGBUS, SIG_DFL);
        rss_install_crash_handler("run 1");
        rss_install_crash_handler("run 2");
        raise(SIGSEGV);
        _exit(0);
    }
    close(fd[1]);
    std::string err;
    char buf[4096];
    for (ssize_t n; (n = read(fd[0], buf, sizeof buf)) > 0;)
        err.append(buf, static_cast<std::size_t>(n));
    close(fd[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    int reports = 0;
    for (std::size_t at = err.find("[crash] run 2 signal"); at != std::string::npos;
         at = err.find("[crash] run 2 signal", at + 1))
        ++reports;
    INFO("stderr of the child:\n" << err);
    CHECK(reports == 1);
    CHECK(WIFSIGNALED(status));
    CHECK(WTERMSIG(status) == SIGSEGV);
}
