// The fatal-signal report: a process that installed the handler twice (one run after another)
// prints one report on a fault and dies with the signal.
//
// Usage: test_crash_report   (no args)

#include <signal.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <string>

#include "compop/util/rssmark.hpp"

using namespace compop;

int main() {
    int fd[2];
    if (pipe(fd) != 0) {
        std::perror("pipe");
        return 1;
    }
    const pid_t pid = fork();
    if (pid == 0) {
        close(fd[0]);
        dup2(fd[1], 2);
        struct rlimit no_core = {0, 0};
        setrlimit(RLIMIT_CORE, &no_core);
        alarm(20);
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
    const bool died = WIFSIGNALED(status) && WTERMSIG(status) == SIGSEGV;
    std::printf("reports %d, died with SIGSEGV %s\n", reports, died ? "yes" : "no");
    if (reports != 1 || !died) {
        std::fprintf(stderr, "FAIL: expected one report and death by SIGSEGV; stderr of the child:\n%s", err.c_str());
        return 1;
    }
    std::printf("crash_report: OK\n");
    return 0;
}
