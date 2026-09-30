set shell := ["bash", "-eu", "-o", "pipefail", "-c"]

# Pass recipe arguments through as real argv via "$@".

set positional-arguments := true

uv_sync := "uv sync --no-progress --all-extras -v"
build_dir := "build/editable" / env('SKBUILD_CMAKE_BUILD_TYPE', 'Release')

default: test

# The build is isolated, as in CI, so it configures and compiles from scratch every time: pass
# CMake options on every build, in CMAKE_ARGS or SKBUILD_CMAKE_DEFINE. uv rebuilds only when a
# source in cache-keys changed, not when the environment did: after changing an option, add
# --reinstall-package gpu-dmrg.

# Build into build/editable/Release and install gpu-dmrg, editable, into .venv.
build *ARGS:
    {{ uv_sync }} "$@"

# The same build in .venv itself: the CMake cache survives, so it always rebuilds, and a C++
# change recompiles only what depends on it.

# Build without isolation, for the C++ edit loop.
build-dev *ARGS:
    {{ uv_sync }} --no-install-project
    {{ uv_sync }} --no-build-isolation-package gpu-dmrg --reinstall-package gpu-dmrg "$@"

# Build, then run the whole suite.
test: build ctest

# --no-sync, so a run never rebuilds; the Python gates run the .venv interpreter.

# Run the suite in the build tree; extra arguments go to ctest.
ctest *ARGS:
    uv run --no-sync ctest --test-dir {{ build_dir }} --output-on-failure --no-tests=error "$@"

# Report where the package and the modules are loaded from.
info:
    uv run --no-sync python -c 'import _dmrg_qops, gpu_dmrg; print(gpu_dmrg.__file__); print(_dmrg_qops.__file__)'
