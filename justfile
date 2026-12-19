set shell := ["bash", "-eu", "-o", "pipefail", "-c"]
set positional-arguments
# comments in a recipe aren't echoed and run as shell lines
set ignore-comments

# A PYTHONPATH from the shell would shadow the packages of the uv environment.
unexport PYTHONPATH

# the end of every pytest run: the summary of the tests that didn't pass, and the slowest tests above 5 s
pytest_report := "-r aR --durations=50 --durations-min=5.0"

git_cliff := "git-cliff==2.14.2"

# List the recipes.
default:
    @just --list

# Run `uv sync`, which installs every dependency group. Extra arguments go to it, e.g. `just build --all-extras`.
build *ARGS:
    uv sync "$@"

# Apply the safe lint fixes and format the code.
fmt:
    # what ruff can't fix is left for `just lint` to report. The fixes first: they can leave code to reformat
    uv run --no-sync ruff check --fix --exit-zero .
    uv run --no-sync ruff format .

# Run every hook on the whole tree.
lint:
    uv run --no-sync prek run --all-files

# Type-check with ty.
typecheck:
    uv run --no-sync ty check

# Run the Python tests. Extra arguments go to pytest, e.g. `just test -m "not slow"`;
# `-n logical --dist loadscope` runs them in parallel (pytest-xdist), as CI does. On macOS, the
# block2 comparisons run in a second pytest process (tests/conftest.py says why).
test *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    if [[ "$(uname)" != Darwin ]]; then
        exec uv run --no-sync pytest {{ pytest_report }} "$@"
    fi
    status=0
    EXA_DMRG_BLOCK2_TESTS=exclude uv run --no-sync pytest {{ pytest_report }} "$@" || status=$?
    # the second process writes its JUnit report next to the first one's, with -block2 in the name
    junit=false
    for arg; do
        shift
        if [[ $junit == true || $arg == --junit-xml=* || $arg == --junitxml=* ]]; then
            arg="${arg%.xml}-block2.xml"
        fi
        junit=false
        if [[ $arg == --junit-xml || $arg == --junitxml ]]; then
            junit=true
        fi
        set -- "$@" "$arg"
    done
    block2=0
    EXA_DMRG_BLOCK2_TESTS=only KMP_DUPLICATE_LIB_OK=TRUE uv run --no-sync pytest {{ pytest_report }} "$@" || block2=$?
    # 5 is "no tests collected", as when the arguments select the modules of one process only
    if (( status == 5 && block2 != 5 )); then status=0; fi
    if (( block2 == 5 && status != 5 )); then block2=0; fi
    exit $(( status != 0 ? status : block2 ))

# Run the C++ tests in the build tree of the extension, a Release build like the extension that
# users get: `EXA_DMRG_BUILD_TESTS=ON just build` builds them. Extra arguments go to ctest.
# EXA_DMRG_CTEST_PRESET picks the test preset: extension-fast also leaves out the label slow.
test-cpp *ARGS:
    ctest --preset "${EXA_DMRG_CTEST_PRESET:-extension}" "$@"

# Build the C++ library and its tests without Python, in Debug, and run them. Extra arguments go
# to the CMake configure step. EXA_DMRG_CTEST_PRESET picks the test preset: cpp-tests-no-python
# leaves out the multi-rank gates that drive Python, which need the project environment.
test-cpp-debug *ARGS:
    cmake --preset cpp-tests "$@"
    cmake --build --preset cpp-tests
    ctest --preset "${EXA_DMRG_CTEST_PRESET:-cpp-tests}"

# Write coverage.xml, and coverage-cpp.xml (SonarQube) and coverage-cpp-cobertura.xml (Codecov). Linux with GCC; leaves the Coverage build installed.
coverage *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    # gcovr reads GCC's data
    export CXX="${CXX:-g++}"
    # uv doesn't notice a change of build type, hence --reinstall-package.
    # `just build --reinstall-package exa-dmrg` restores the normal build.
    SKBUILD_CMAKE_BUILD_TYPE=Coverage uv sync --inexact --no-default-groups --group test --group cpp-analysis \
        --reinstall-package exa-dmrg
    # counters of an older build don't match the new one
    find build -name '*.gcda' -delete
    # every step runs, also after a failed one: the analysis wants the reports of a failing run too
    status=0
    uv run --no-sync coverage run -m pytest {{ pytest_report }} "$@" || status=$?
    uv run --no-sync coverage xml || status=$?
    uv run --no-sync coverage report || status=$?
    { cmake --preset cpp-coverage && cmake --build --preset cpp-coverage && ctest --preset cpp-coverage; } || status=$?
    # an element-wise lambda of a hot loop runs more than 2^32 times at -O0 (the counters are
    # atomic): gcovr warns about such a count instead of stopping without a report
    uv run --no-sync gcovr --filter '^cpp/' --exclude '^cpp/tests/' --exclude-throw-branches \
        --exclude-unreachable-branches --gcov-ignore-parse-errors=suspicious_hits.warn_once_per_file \
        --print-summary --sonarqube coverage-cpp.xml --cobertura coverage-cpp-cobertura.xml build || status=$?
    exit $status

# Run the C++ and Python tests with ASan and UBSan. Linux with GCC; leaves the sanitizer build installed.
asan-ubsan *ARGS:
    {{ just_executable() }} asan-ubsan-cpp
    {{ just_executable() }} asan-ubsan-python "$@"

# Run the C++ tests with ASan and UBSan. `just asan-ubsan-cpp cpp-sanitizers-full` adds the heavy tests and ASan's pointer-pair checks.
asan-ubsan-cpp preset="cpp-sanitizers":
    # The test presets of the sanitizers keep Open MPI off UCX (OMPI_MCA_pml=ob1 and the others),
    # whose initialization crashes under ASan; the Python tests do the same.
    cmake --preset cpp-sanitizers
    cmake --build --preset cpp-sanitizers
    ctest --preset {{ preset }}

# Run the Python tests against an extension built with ASan and UBSan. Linux with GCC; leaves the sanitizer build installed.
asan-ubsan-python *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    export CXX="${CXX:-g++}"
    # uv doesn't notice a change of flags, hence --reinstall-package.
    # `just build --reinstall-package exa-dmrg` restores the normal build.
    SKBUILD_CMAKE_DEFINE=EXA_DMRG_SANITIZER=asan-ubsan SKBUILD_CMAKE_BUILD_TYPE=Debug \
        uv sync --inexact --no-default-groups --group test --reinstall-package exa-dmrg
    # CPython isn't instrumented: preload ASan (and libstdc++, for exceptions). CPython's leaks at exit are
    # expected, so leak checks are off; the C++ tests check leaks.
    LD_PRELOAD="$("$CXX" -print-file-name=libasan.so):$("$CXX" -print-file-name=libstdc++.so.6)" \
    ASAN_OPTIONS=detect_leaks=0:detect_stack_use_after_return=1:halt_on_error=1 \
    UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
    OMPI_MCA_pml=ob1 OMPI_MCA_osc=^ucx OMPI_MCA_btl=^uct \
        uv run --no-sync pytest --capture=no {{ pytest_report }} "$@"

# Run the C++ tests with ThreadSanitizer, built with Clang.
tsan:
    # with OpenMP on Linux, set OMP_TOOL_LIBRARIES to the libarcher.so of clang++'s LLVM
    cmake --preset cpp-tsan
    cmake --build --preset cpp-tsan
    ctest --preset cpp-tsan

# Run the pinned clang-tidy on the C++ files given, or on every source of cpp/, one process per source.
clang-tidy *FILES:
    # the bindings need nanobind, so they aren't in these compile commands
    cmake --preset cpp-tests
    uv run --no-sync python tools/clang_tidy.py "$@"

# Write the compile commands that SonarQube reads, build/sonar/compile_commands.json: the engine
# with its CUDA backend and the bindings, configured and not built. Needs the CUDA toolkit and the
# group bindings (nanobind). Extra arguments go to the CMake configure step.
sonar-compile-commands *ARGS:
    uv run --no-sync cmake --preset sonar -Dnanobind_DIR="$(uv run --no-sync python -m nanobind --cmake_dir)" "$@"

# Regenerate the type stub of the C++ extension and format it as the hooks want it.
stub:
    uv run --no-sync python -m nanobind.stubgen --module exa_dmrg._core --output-file src/exa_dmrg/_core.pyi
    # the generator writes `import numpy` and dict() calls: only ruff's unsafe fixes rewrite them
    uv run --no-sync ruff check --fix --unsafe-fixes --quiet src/exa_dmrg/_core.pyi
    uv run --no-sync ruff format --quiet src/exa_dmrg/_core.pyi

# Build the documentation site (Fumadocs, Node) into docs/out.
docs:
    cd docs && npm ci && npm run build

# Serve the documentation site with live reload.
serve-docs:
    cd docs && npm ci && npm run dev

# Build the sdist and the wheel into dist/. Extra arguments go to `uv build`.
dist *ARGS:
    uv build "$@"

# Test built CPU wheels against the machine's MPI: mpi4py from its wheel or built from source
# (MPI4PY), plus extra requirements such as an MPI from PyPI (tools/cibw/test-wheel-mpi.sh)
test-wheel WHEELS MPI4PY='wheel' *PACKAGES:
    bash tools/cibw/test-wheel-mpi.sh {{ quote(WHEELS) }} {{ quote(MPI4PY) }} {{ PACKAGES }}

# Preview the changelog entry of the next release
changelog:
    #!/usr/bin/env bash
    set -euo pipefail
    ref=$(sed -nE 's|.*Algorithmiq/release-tools/.github/workflows/release.yml@([^[:space:]]+).*|\1|p' \
        .github/workflows/release.yml)
    # git-cliff links the PR numbers through GITHUB_REPOSITORY, as in the release PR
    repo=${GITHUB_REPOSITORY:-$(git remote get-url origin | sed -E 's#^.*github\.com[:/]##; s#\.git$##')}
    GITHUB_REPOSITORY="$repo" uvx --from {{ git_cliff }} git-cliff --unreleased \
        --config-url "https://raw.githubusercontent.com/Algorithmiq/release-tools/$ref/cliff.toml"
