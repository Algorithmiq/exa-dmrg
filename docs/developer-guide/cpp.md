# The C++ extension

`exa-dmrg` has a C++ extension, the Python module `exa_dmrg._core`, built with
[nanobind], [scikit-build-core] and CMake. It uses Python's stable ABI (abi3): one wheel per
platform serves Python 3.11 and later. That needs nanobind's [split mode](#split-mode), which has limits.

## Layout

| Path | What it is |
|---|---|
| `CMakeLists.txt` | The project: the C++ standard (`20`, the answer `cxx_standard`), hidden symbols, the option `EXA_DMRG_BUILD_TESTS`. |
| `CMakePresets.json` | The presets `extension`, `cpp-tests`, `cpp-sanitizers`, `cpp-tsan` and `cpp-coverage` (see [Presets](#presets-and-the-c-tests)). |
| `cmake/CompilerFlags.cmake`, `cmake/BuildTypeFlags.cmake` | The warnings and the frame pointers, and the flags of the build types (see [Compiler flags](#compiler-flags)). |
| `cmake/Sanitizers.cmake` | The sanitizer profiles (see [Sanitizers](#sanitizers-and-clang-tidy)). |
| `cmake/LinearAlgebra.cmake` | BLAS and LAPACK: the target `exa_dmrg::lapack`, from OpenBLAS's CMake package, `BLA_VENDOR` or `EXA_DMRG_LAPACK_LIBRARIES`, and a test program that reports how OpenBLAS threads. |
| `cpp/CMakeLists.txt`, `cpp/include/compop/`, `cpp/src/compop/` | The engine `compop`, the C++ library without Python. Every directory has a `CMakeLists.txt` that adds its own files to the target with `target_sources`: the public headers to the file set `headers` (base `cpp/include`), the sources, and the headers private to the engine to the file set `private_headers` (base `cpp/src`). A new file goes in the `CMakeLists.txt` of its directory. |
| `cpp/bindings/module.cpp` | The nanobind module `_core`, with the docstrings. |
| `cpp/tests/` | The C++ unit tests: plain programs, with the checks of `test_util.hpp`. |
| `src/exa_dmrg/_core.pyi` | The type stub of the module. Generated: don't edit it. |
| `src/exa_dmrg/__init__.py` | The public API. It re-exports the names of `_core`, so the API reference documents them. |
| `tests/test_compiled.py` | The Python tests of the module. |
| `.clang-format`, `.gersemirc`, `.clang-tidy` | The settings of the formatters and of clang-tidy. |

Keep the code that doesn't need Python in the library, and only the glue in `module.cpp`: the
library builds and is tested without Python.

To change the C++ standard, run `uvx copier update --trust --skip-tasks -d cxx_standard=<17, 20 or 23>`,
or change `CMAKE_CXX_STANDARD` in `CMakeLists.txt` and `cxx_std_20` in
`cpp/CMakeLists.txt` and `cpp/src/compop/comm/CMakeLists.txt`. nanobind needs C++17 at least. The example compiles with all three.

## Building

`uv sync` compiles the extension and installs the package in editable mode. `uv build` makes the
source distribution and the wheel. Both are release builds. The build tree of `uv sync` is
`build/editable/Release`, where editors find `compile_commands.json` (the VS Code settings point to
it).

The commands for the bindings name the nanobind headers of uv's temporary build environment, which
uv deletes after the build, so an editor can't find `<nanobind/nanobind.h>` in `module.cpp`. Build
against the nanobind of the project environment instead (until uv rebuilds):

```
uv sync --reinstall-package exa-dmrg -C cmake.define.nanobind_DIR="$(uv run --no-sync python -m nanobind --cmake_dir)"
```

uv rebuilds when a cache key changes. `[tool.uv] cache-keys` lists `pyproject.toml`, the CMake
files, the C++ sources and headers of `cpp/` (`.h`, `.hpp`, `.inl`, `.cpp`, `.cc`, `.cxx`), and
the git tags (the version). Add any other kind of file that you add to the build. uv doesn't see
a change of compiler or flags: after one, run `uv sync --reinstall-package exa_dmrg`.

The build needs a C++ compiler on the `PATH`. CMake and Ninja come from PyPI when the machine has
none. See [The toolchain](#the-toolchain).

## Presets and the C++ tests

`just test-cpp` runs the C++ tests in the build tree of the extension, `build/editable/Release`:
they test the Release build that users get, and the engine is compiled once for the Python and the
C++ tests.

```
EXA_DMRG_BUILD_TESTS=ON just build
just test-cpp
```

With `EXA_DMRG_BUILD_TESTS=ON`, `uv sync` also builds the tests, and the MPO engine of
`packages/mpo/` with its C++ tests (ctest label `mpo`); uv rebuilds when the variable changes, and a
plain `just build` leaves them out again. The test preset `extension` runs them, without the tests
labelled `long`. Never configure that preset: scikit-build-core configures the tree, with Python
and nanobind settings that a configure from the preset would lose. The multi-rank gates that drive
Python run the interpreter of `.venv`, as the Python of that tree is uv's isolated build
environment.

The other presets build `cpp/` and its tests without Python, in Debug, into `build/cpp-*`:

| Preset | What it does |
|---|---|
| `cpp-tests` | A debug build of the library and the tests, and of the MPO engine of `packages/mpo/` with its tests (ctest label `mpo`). `just test-cpp-debug` runs it, for a debugger. |
| `cpp-sanitizers` | The same without the MPO engine, with AddressSanitizer and UndefinedBehaviorSanitizer. |
| `cpp-tsan` | The same without the MPO engine, with ThreadSanitizer, built with Clang. |
| `cpp-coverage` | The same without the MPO engine, with the build type `Coverage` ([Coverage](#coverage)). |

The MPO engine's Python module and its two Python tests are built when the Python that CMake
finds has nanobind: `uv run --no-sync just test-cpp-debug` uses the one of `.venv`. The build tree
of the extension has neither. The other presets
leave the engine out: under a sanitizer its Python tests would load an instrumented module into
a CPython that isn't, and the coverage measures `cpp/` only.

`just test-cpp-debug` configures, builds and runs the tests with the preset `cpp-tests`:

```
cmake --preset cpp-tests
cmake --build --preset cpp-tests
ctest --preset cpp-tests
```

`EXA_DMRG_BUILD_TESTS` is `OFF` by default, so a plain `uv sync` and the wheel builds never compile
the tests. The tests use no framework: each is a program that returns non-zero when one of the
checks of `cpp/tests/test_util.hpp` (`CHECK`, `CHECK_CLOSE`) fails.

`test.yml` runs the C++ tests (`just test-cpp`) once per runner, on Python 3.14: Linux x86_64 and
aarch64, and macOS in the full tier. They run in the build tree of the extension that the job's
Python tests use, so the job compiles the engine once. The C++ code doesn't depend on the Python version, but the
compiler, the BLAS and the MPI of each runner can change what it does.

The analyses that run in CI when the C++ code changes, the sanitizers and clang-tidy, are in
[Sanitizers and clang-tidy](#sanitizers-and-clang-tidy).

## Sanitizers and clang-tidy

**Sanitizers.** The cache variable `EXA_DMRG_SANITIZER` selects a profile for the
targets of the project. nanobind is built without it.

| Value | What it does |
|---|---|
| `none` | The default. |
| `asan-ubsan` | AddressSanitizer and UndefinedBehaviorSanitizer, with the bounds and float-cast checks, and the pointer checks with GCC. |
| `tsan` | ThreadSanitizer. |

The presets `cpp-sanitizers` and `cpp-tsan` set it, and their test presets set the options of the
sanitizers, so a run on your machine is a run of CI. `just tsan` runs the TSan preset. `just asan-ubsan`
runs the other one, and the Python tests too (see below). The ASan preset alone is:

```
cmake --preset cpp-sanitizers
cmake --build --preset cpp-sanitizers
ctest --preset cpp-sanitizers
```

The profiles work with GCC, Clang and Apple Clang, and stop at the first finding. CMake fails on
MSVC. LeakSanitizer runs on Linux only. Run `cpp-sanitizers` before you change anything that
handles memory. `cpp-tsan` only finds races in code that runs on several threads, and the example
has none: use it when you add threads. Programs run slower under both, so their test presets leave
out the tests labelled `long`, as `cpp-tests` does: under a sanitizer each takes minutes.
`cpp-sanitizers` also leaves out the tests labelled `heavy`, which take a quarter of an hour each
under ASan, and ASan's pointer-pair checks (`detect_invalid_pointer_pairs`), which call the runtime
at every comparison of two pointers. The test preset `cpp-sanitizers-full` runs both: CI runs it on
`main`, and `just asan-ubsan-cpp cpp-sanitizers-full` on your machine. They
leave out the multi-rank gates that drive Python as well (label `python`), since CPython isn't
instrumented: `just asan-ubsan` runs pytest with the ASan runtime preloaded instead. `cpp-tsan`
also leaves out the tests labelled `tsan-race`, which have a known race with an open issue (the
comment in `cpp/tests/CMakeLists.txt` names it). The presets also keep Open MPI off UCX, whose
initialization crashes under both, and PMIx's data store off shared memory (`OMPI_MCA_pml=ob1`
and the others, `PMIX_MCA_gds=hash`).

`cpp-tsan` builds with `clang++`, on every platform, because GCC's libgomp isn't TSan-aware. It
reads the suppressions in `cpp/tests/tsan.supp`, which already ignore the locking of LLVM's libomp.
For OpenMP code under TSan on Linux, install `libomp-<version>-dev` for your `clang++` and set
`OMP_TOOL_LIBRARIES=/usr/lib/llvm-<version>/lib/libarcher.so` (LLVM's Archer tool).

TSan turns ASLR off for the program when the kernel randomizes too many bits of mmap (32 on
Ubuntu 24.04 and later). Docker's seccomp profile forbids that, so the DevContainer runs without
it (`securityOpt` in `devcontainer.json`). In another container, TSan stops with `incompatible
memory layout but was unable to disable ASLR`: run it with `--security-opt seccomp=unconfined`.
The `tsan` job of `qa.yml` does both. If the C++ code doesn't use threads, TSan finds nothing:
remove the job.

The Python tests can run against an extension built with `asan-ubsan`. CPython isn't instrumented,
so preload the runtime of ASan (and libstdc++ on Linux, for the C++ exceptions of the extension).
Turn leak checks off, because CPython keeps objects until it exits, and don't capture the output of
pytest. `nanobind-backend` isn't instrumented, and ASan accepts that. On Linux, `just asan-ubsan`
runs the C++ tests with `cpp-sanitizers` (`just asan-ubsan-cpp`), then the Python tests like this
(`just asan-ubsan-python`):

```
export CXX="${CXX:-g++}"  # any GCC, e.g. g++-14: the runtimes preloaded below are its own
SKBUILD_CMAKE_DEFINE=EXA_DMRG_SANITIZER=asan-ubsan SKBUILD_CMAKE_BUILD_TYPE=Debug \
  uv sync --reinstall-package exa-dmrg
LD_PRELOAD="$("$CXX" -print-file-name=libasan.so):$("$CXX" -print-file-name=libstdc++.so.6)" \
  ASAN_OPTIONS=detect_leaks=0:detect_stack_use_after_return=1:halt_on_error=1 \
  UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
  uv run --no-sync pytest --capture=no
```

The recipe leaves the sanitizer build installed: `just build --reinstall-package exa-dmrg`
restores the normal build. uv doesn't see a change of flags, hence `--reinstall-package`. On macOS, build with Apple Clang (without `CXX=g++`) and run the tests with
`DYLD_INSERT_LIBRARIES="$(clang -print-file-name=libclang_rt.asan_osx_dynamic.dylib)"
ASAN_OPTIONS=... .venv/bin/python -m pytest --capture=no`. That interpreter isn't stripped of the
variable by the system's protection.

**clang-tidy.** `.clang-tidy` lists the checks, and clangd reads it. Run clang-tidy on the plain C++
build, as CI does. The compile database of `uv sync` points to a temporary environment that is
deleted after the build. `just clang-tidy cpp/src/stats.cpp` runs it on the files that you give, or on
every source of `cpp/` without arguments. A header selects the sources that include it directly, or,
when there are none, those that include it through the fewest other headers, and every source when
no source includes it. The findings stay in the files that you gave. The recipe configures the preset, then
`tools/clang_tidy.py` runs one clang-tidy per source, in parallel. For one source, that is:

```
cmake --preset cpp-tests
uv run --group cpp-analysis clang-tidy -p build/cpp-tests cpp/src/stats.cpp
```

The version is pinned in the dependency group `cpp-analysis`, because a new release brings new
checks. The DevContainer and the Nix shell (`clang-tools`) have their own version, so a new check
may show in CI only. On macOS the PyPI wheel can't find the standard library (`'cstddef' file not found`): the recipe adds
`--extra-arg=-isysroot --extra-arg="$(xcrun --show-sdk-path)"`, and so must you, if you run clang-tidy yourself.
The bindings (`cpp/bindings`) aren't in the compile database of the preset, so clang-tidy skips them.

**In QA.** None of these jobs is a required check, none runs in the merge queue, and each has a
timeout. They are in `qa.yml`:

| Job | What it does |
|---|---|
| `cpp-changes` | Says whether the C++ code changed. On a pull request it compares the head with the base using git, and looks at `cpp/`, `CMakeLists.txt`, `cmake/`, `CMakePresets.json`, `pyproject.toml` and the configuration of the analyses (`.clang-tidy`, `uv.lock`, `justfile`, `tools/clang_tidy.py`, `qa.yml`, `.github/problem-matchers/`). On `main` and on demand the answer is always yes. It also lists the C++ files that changed, or all of them when the configuration of the analyses changed. |
| `asan-ubsan` | `just asan-ubsan-cpp`: the C++ tests with `cpp-sanitizers`. GCC. |
| `asan-ubsan-python` | `just asan-ubsan-python -m "not slow"`: the fast Python tests against an extension built with `asan-ubsan`, as above. A job of its own, because with the C++ tests they don't fit in one job's time. GCC. |
| `tsan` | `just tsan`: the C++ tests with `cpp-tsan`, built with Clang. Only these: TSan can't load into a stock CPython. |
| `clang-tidy` | `just clang-tidy`: the pinned clang-tidy on the C++ files that changed, with the compile commands of `cpp-tests`. A header that changed is analyzed through the sources nearest to it, as above. Advisory: the findings are warning annotations on the lines of the files that changed, and never fail the job. |

The four jobs that need `cpp-changes` don't run (and show as skipped) when it says no, and on a
draft pull request.

## Coverage

The build type `Coverage` instruments the code for [gcov]: `-O0 --coverage -fprofile-update=atomic`.
`-O0` keeps the line counts exact, and the atomic update keeps the counters right in threaded code.
Use GCC, whose data [gcovr] reads without options.

Two runs cover the C++ code: the Python tests, which call the library through the bindings, and
the C++ tests without the label `long`, as in the other test presets. gcovr merges both into one report of `cpp/`.
The job `coverage` of `qa.yml` does this on Linux (`just coverage`). gcovr writes the report in two
formats: `coverage-cpp.xml` for SonarQube and the Cobertura report `coverage-cpp-cobertura.xml` for
Codecov.
The job uploads `coverage-cpp-cobertura.xml` to Codecov.

To measure on your machine, on Linux (the DevContainer, for example), run `just coverage`. It writes
`coverage.xml`, `coverage-cpp.xml` and `coverage-cpp-cobertura.xml`, and leaves the Coverage build installed:
`just build --reinstall-package exa-dmrg` restores the normal build. The recipe does:

```
CXX=g++ SKBUILD_CMAKE_BUILD_TYPE=Coverage uv sync --reinstall-package exa-dmrg
uv run pytest
cmake --preset cpp-coverage && cmake --build --preset cpp-coverage && ctest --preset cpp-coverage
uv run --group cpp-analysis gcovr --filter '^cpp/' --exclude '^cpp/tests/' --html-details coverage-cpp.html build
```

Run `uv sync --reinstall-package exa-dmrg` again to get the normal build back. Skip the first
two commands to measure the C++ tests alone. On macOS, GCC can't load the extension (see
[The toolchain](#the-toolchain)), so run the last two commands with a GCC from Homebrew or Nix and
give gcovr its `gcov` (`--gcov-executable gcov-15`).

## Compiler flags

`cmake/CompilerFlags.cmake` sets the warnings and the frame pointers. `CMakeLists.txt` includes it
before any target, so that it also covers what `FetchContent` brings in. Keep that order.

**Build types.** `cmake/BuildTypeFlags.cmake` sets the defaults for GCC, Clang and Apple Clang.

| Build type | Flags | Used by |
|---|---|---|
| Release | `-O3 -DNDEBUG` | `uv sync` and `uv build` (`cmake.build-type` in `pyproject.toml`), so also `just test-cpp` |
| RelWithDebInfo | `-O3 -g -DNDEBUG` | Nothing by default. Release code with debug info, for profilers and debuggers. |
| Debug | `-O0 -g3` | The presets, and the extension of `just asan-ubsan-python`. A sanitizer profile adds `-O1` to the code of the project, which wins over `-O0`. |

Clang and Apple Clang add `-fno-limit-debug-info` to Debug and RelWithDebInfo, so that debuggers see
the types of the standard library.

To replace the flags of a build type, pass `-DCMAKE_CXX_FLAGS_RELEASE=...` to CMake (or the type
that you build), or `-C cmake.define.CMAKE_CXX_FLAGS_RELEASE=...` to `uv sync`. To add flags to
every build type, set `CXXFLAGS`.

**Warnings.** The library `exa_dmrg::compiler_flags` has `-Wall -Wextra -Wconversion` and a few
more. Every target of the project calls `exa_dmrg_configure_target(<target>)`, which links
it. Do the same for a new target. nanobind doesn't get these flags.

**Warnings as errors.** The option `EXA_DMRG_WARNINGS_AS_ERRORS` sets CMake's
`COMPILE_WARNING_AS_ERROR` (`-Werror`) on the same targets, and
`cmake --compile-no-warning-as-error` overrides it for one build. It is `OFF` by default, so a
newer compiler's warning doesn't fail `uv sync` or a wheel build. The presets turn it `ON`, so the C++ tests fail on a warning in `cpp/include`, `cpp/src` and
`cpp/tests`. Only `uv sync` builds the bindings. To check them:

```
uv sync --reinstall-package exa_dmrg -C cmake.define.EXA_DMRG_WARNINGS_AS_ERRORS=ON
```

**A flag for one target.** Fix the code first. Otherwise add the flag after the
`exa_dmrg_configure_target` call of that target:

```
target_compile_options(<target> PRIVATE -Wno-<warning>)
```

**Frame pointers.** [PEP 831](https://peps.python.org/pep-0831/) asks every compiled component of a
Python process to keep frame pointers, leaf functions included (CPython does since 3.15). Profilers
such as perf, eBPF tools and py-spy then walk the stack. scikit-build-core doesn't pass the flags of
`sysconfig` to CMake, so the file adds `-fno-omit-frame-pointer` and `-mno-omit-leaf-frame-pointer`
to every target, for the compilers that accept them. Don't replace `CMAKE_CXX_FLAGS` in a way that
drops them. For C code, add the same loop with `check_c_compiler_flag`. The architecture-specific
flags of the PEP (s390x needs `-mbackchain`) are up to your project.

To check that the flags reach the compiler, after `uv sync`:

```
jq -e 'all(.[]; .command | contains("-fno-omit-frame-pointer") and contains("-mno-omit-leaf-frame-pointer"))' \
  build/editable/Release/compile_commands.json
```

**`nanobind-backend` has no frame pointers on x86_64 Linux.** Its wheel holds the compiled runtime
of nanobind ([split mode](#split-mode)). Of its 301 functions with unwind information, 2 set up a
frame (measured). A profiler that walks frame pointers, such as `perf record -g`, loses the Python
frames at the backend. DWARF unwinding still works (`perf record --call-graph dwarf`, gdb). Your own
code is not affected. An upstream request to build the wheel with frame pointers is pending.

## The type stub

nanobind's `stubgen` generates `src/exa_dmrg/_core.pyi` from the signatures and docstrings of
`cpp/bindings/module.cpp` (write them in Google style). The stub is committed, so type checkers,
editors and the API reference see the compiled API without a build. The `nanobind` package is in
the `dev` group for this.

Regenerate and format it when `module.cpp` changes, and commit the result. `just stub` does:

```
uv run python -m nanobind.stubgen --module exa_dmrg._core --output-file src/exa_dmrg/_core.pyi
uv run prek run --files src/exa_dmrg/_core.pyi
```

The `lint` workflow runs `just stub` on every pull request and fails when the result differs.

## Lint

The `clang-format` and `gersemi` hooks of `prek.toml` format the C++ and CMake files on commit, and
the `lint` workflow runs them too. Both are PyPI packages: install nothing. `.clang-format` and
`.gersemirc` are the organization's settings, the same as in the other C++ projects.

`.clang-tidy` has a conservative set of checks. No hook runs clang-tidy: it is slow, and its
result depends on the platform.
The `clang-tidy` job of `qa.yml` runs `just clang-tidy` on the pull requests that change the C++ code.
[Sanitizers and clang-tidy](#sanitizers-and-clang-tidy) says how to run it yourself.

## Split mode

nanobind can compile its runtime into every extension, or ship it as a package. This project uses
**split mode** (`BACKEND_MODULE nanobind_backend` in `cpp/bindings/CMakeLists.txt`). The module
imports the compiled runtime from the package `nanobind-backend`, a runtime dependency in
`pyproject.toml`. `wheel.py-api` is `cp311`, so one `cp311-abi3` wheel per platform serves every
later Python. nanobind's own `STABLE_ABI` option starts at Python 3.12 and would need a second wheel
for older Pythons. The template has no such variant.

The limits:

- **No upper bound** on `nanobind-backend` in `pyproject.toml`: nanobind's documentation says not
  to set one.
- **A new Python needs a `nanobind-backend` wheel first.** It has no source distribution. Before you
  raise `max_python_version`, check that PyPI has its wheel for the new version.
- **The toolchain must match the backend's platform ABI:** GCC or Clang with libstdc++ on Linux
  (glibc, so no musllinux wheel), Apple Clang with libc++ on macOS. Another toolchain builds an
  extension that fails to import with `this extension was built for the platform ABI ...`, for
  example GCC on macOS. Don't link the C++ runtime statically.
- **`--no-deps` installs must add `nanobind-backend`.** Without it, importing the package fails
  with "the nanobind backend module 'nanobind_backend' is not installed".
- **The dependency scan and the license check read it** like any package of `uv.lock`. It declares
  its license only with the classifier `License :: OSI Approved :: BSD License`, which the license
  policy accepts.

## Dependencies

The template adds no C++ dependency besides nanobind (a build requirement from PyPI). The [dependency scan](dependency-scan.md) reads lock files, and C++
has none that it knows: **it doesn't see a C++ dependency that CMake fetches**. Prefer a PyPI
package, which `uv.lock` records. To fetch one, pin the archive by SHA256 (or the commit by SHA,
never a branch), keep it out of `.gitmodules` (the `forbid-submodules` hook rejects submodules, and
they don't reach the source distribution), and read the release notes when you update it.

## Release wheels

`build-dist.yml` builds the source distribution in one job and the wheels in a matrix, with
[cibuildwheel](https://cibuildwheel.pypa.io). `deploy.yml` calls it for a release, and `build.yml`
as a test:

- on a pull request based on `main` or on a release branch that changes what the wheels are
  made of: the packaging tables of `pyproject.toml` (`[build-system]`, `[project]`,
  `[tool.scikit-build]`, `[tool.cibuildwheel]` and the `test`, `cu12` and `cu13` groups), the
  CMake files, `tools/cibw`, the bindings, `comm/mpi.cpp`, the loader of the MPI variants and the
  build and publish workflows.
  `tools/cibw/packaging_changed.py` decides. The rest of the code is tested from source by
  `test.yml`. A pull request builds the CPU and the cu12 wheel of Linux x86_64 only, and tests
  cu12 on a GPU; a stacked pull request builds none until it is based on `main`;
- in the merge queue and every night, all of them;
- by hand: **Actions → Build → Run workflow** on your branch.

| Package | Platform | Runner |
|---|---|---|
| `exa-dmrg` | Linux x86_64 | `ubuntu-26.04` |
| `exa-dmrg` | Linux aarch64 | `ubuntu-26.04-arm` |
| `exa-dmrg` | macOS arm64 (15.0 or newer) | `macos-15` |
| `exa-dmrg-cu12`, `exa-dmrg-cu13` | Linux x86_64 | `ubuntu-26.04` |
| `exa-dmrg-cu12`, `exa-dmrg-cu13` | Linux aarch64 (GH200) | `ubuntu-26.04-arm` |

`EXA_DMRG_WHEEL_VARIANT` (`cpu`, `cu12` or `cu13`) picks the package:
`tools/cibw/set-variant.py` renames it in cibuildwheel's copy of the project and adds NVIDIA's
wheels of the CUDA libraries to its dependencies. The x86_64 CUDA wheels have machine code for
the architectures 75, 80 and 90 (T4, A100, H100), the aarch64 ones, for the GH200, for 90 only
(`CUDAARCHS` in `[[tool.cibuildwheel.overrides]]`). Both have the PTX of 90, which the driver of
a newer GPU compiles. `build-dist.yml` runs the tests of the x86_64 ones on the T4 runners, and
those of the aarch64 ones on the CPU only: there is no arm GPU runner. Every wheel has the
extension once per MPI ABI family, `_core.mpich` and
`_core.openmpi`, and `src/exa_dmrg/_mpi_abi.py` imports the one that matches the MPI library
of mpi4py. `tools/cibw/check_wheel.py` audits every repaired wheel: what it links, what it
bundles (neither MPI nor CUDA) and its RPATHs.

There is no Windows, Intel macOS or musllinux wheel (`nanobind-backend` has no musllinux wheel
either). Without a wheel, a platform installs from the source distribution, which needs a
compiler, CMake, MPI, OpenMP and BLAS/LAPACK.

The extension is built in [split mode](#split-mode) against the stable ABI of Python 3.11,
the oldest the project supports. That gives **one wheel per platform and package**, which serves
every later Python. The `build` setting also names Python 3.14, the newest: cibuildwheel
doesn't build again, but runs the tests of the wheel on that Python too. The wheel is repaired
(auditwheel on Linux, delocate on macOS).

The settings are in the `[tool.cibuildwheel]` tables of `pyproject.toml`, so that a build on your
machine and the workflow use the same ones. Don't add `CIBW_*` variables to the workflow: they
override the file. The tests (`tools/cibw/run-tests.sh`) run the fast tier of `pytest` and a
two-rank run, once against MPICH and once against Open MPI from PyPI, in a new environment with
the wheel and the `test` group.

**Toolchains.** On Linux, cibuildwheel builds in the `manylinux_2_28` container, which has GCC 14
and libstdc++, the toolchain that the platform ABI of `nanobind-backend` expects. scikit-build-core
takes CMake and Ninja from PyPI when the image has none. The macOS runner builds with Apple Clang.

<<<<<<< HEAD:docs/developer-guide/cpp.md
=======
**BLAS.** The wheels bundle the OpenMP build of OpenBLAS, which threads the engine's large
LAPACK calls. On Linux, `tools/cibw/build-openblas.sh` builds it from a pinned release, with the
kernels of the CPUs of its `DYNAMIC_LIST`, which OpenBLAS picks from at run time: those of the
EuroHPC machines (AMD Zen 2 to 6, Intel Ice Lake and Sapphire Rapids, Neoverse V1 and V2, A64FX),
Haswell for older x86-64 CPUs and Neoverse N1 for Ampere Altra; older Arm cores get the generic
ARMv8 kernels. AlmaLinux 8's OpenBLAS is 0.3.15, older than Sapphire
Rapids, and generic on aarch64. The job `build-openblas` of `build-dist.yml` builds it once per
architecture in the `manylinux_2_28` image that cibuildwheel pins (`tools/cibw/openblas-archive.sh`
has its digests, and `tools/cibw/check_manylinux_pin.py`, which the job runs first, fails when
Dependabot moves cibuildwheel without them), and the wheel jobs
unpack the archive in cibuildwheel's container (`EXA_DMRG_OPENBLAS_ARCHIVE`); a build on your
machine builds it in the container. Main caches the archive under the hash of the two scripts, so
the other runs skip the build of about 11 minutes until a script changes; a release builds it. On
macOS it is Homebrew's, and the macOS wheel job doesn't wait for `build-openblas`. An OpenMP build
of OpenBLAS sets the OpenMP thread count with the BLAS one, so `blas_set_threads` sets it back.
0.3.34 keeps the BLAS thread count it is set to, where 0.3.15 sets it to OpenMP's at every call
outside a parallel region and lowers the OpenMP thread count to its `MAX_THREADS`, 128.
`tools/cibw/check_blas.py`, in the tests of every wheel, checks the bundled OpenBLAS is the OpenMP
build, that the OpenMP thread count is `OMP_NUM_THREADS` after the engine's load and after a short
solve, and that BLAS has one thread after a matrix product and after the solve.

>>>>>>> 57fb632 (build(wheels): 📦 build OpenBLAS 0.3.34 with the kernels of current CPUs for the Linux wheels (#211)):docs/content/docs/developer-guide/cpp.mdx
**macOS.** The wheel needs macOS 15 (`MACOSX_DEPLOYMENT_TARGET` in `[tool.cibuildwheel.macos]`),
which the Homebrew builds of libomp and OpenBLAS that delocate bundles in it are built for.

**Building the wheel on your machine.** On Linux with Docker or Podman, from the project root in a
git checkout with the tags, which give the version:

```
uvx cibuildwheel --platform linux
EXA_DMRG_WHEEL_VARIANT=cu12 uvx cibuildwheel --platform linux --archs x86_64  # a CUDA wheel
```

The wheel is in `wheelhouse/`. `uvx cibuildwheel --print-build-identifiers` shows what would be
built. On macOS, cibuildwheel installs Pythons of python.org on your machine: run `build.yml` from
the Actions tab (**Run workflow**) on your branch instead. A plain `uv build` makes a wheel for your
platform only, without the `manylinux` repair.

## The toolchain

You need GCC or Clang for the standard that you chose, which matches the platform ABI of the
backend (see [Split mode](#split-mode)). Windows and MSVC aren't supported.

- **Linux:** GCC or Clang with libstdc++. The DevContainer has `build-essential`, CMake, Ninja,
  gdb, clang-tidy, and Clang with its sanitizer runtimes for `cpp-tsan`.
- **macOS:** the Xcode command line tools (`xcode-select --install`), which have Apple Clang with
  libc++. A GCC from Homebrew or Nix can't load the extension.
- **Nix:** the shell of `flake.nix` has CMake, Ninja, `clang-tools` and the compiler of the standard
  environment, and `clang++` on Linux: see [Nix development shell](nix.md).

For the presets, install CMake and Ninja with your package manager, or run them from PyPI
(`uvx --from cmake cmake ...`). The build of `uv sync` doesn't need them installed.

[nanobind]: https://nanobind.readthedocs.io
[scikit-build-core]: https://scikit-build-core.readthedocs.io
[gcov]: https://gcc.gnu.org/onlinedocs/gcc/Gcov.html
[gcovr]: https://gcovr.com
