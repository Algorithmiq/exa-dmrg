# Writing Tests

Unit tests are an important part of writing software. Their usefulness comes in many ways:

* it allows you to make quick verification of the changes applied
* it makes sure that the code you are using is correct
* it speeds up refactoring and optimization of the code

Therefore it is important to have many tests, which helps identifying potential issues.

Run the tests with `just test`. Extra arguments go to `pytest`: `just test -m "not slow"`,
`just test tests/test_package.py -x`. `just --list` shows the other recipes. Every recipe that
runs pytest passes it the variable `pytest_report` of the `justfile`:
`-r aR --durations=50 --durations-min=5.0`, the summary of the tests that didn't pass, and the
slowest tests above 5 seconds.

### The block2 comparisons on macOS

Some modules compare against block2. They are listed in `BLOCK2_MODULES` in `tests/conftest.py`,
which marks their tests `block2`: list a new module that imports block2 there. On macOS, block2's
wheel carries its own OpenMP runtime and the engine links another one; a process that loads both
aborts unless `KMP_DUPLICATE_LIB_OK=TRUE` is set, and the runtime warns that this can give wrong
results without an error. So on macOS `just test` runs pytest twice, with the same arguments:

1. every module except the block2 ones, which it doesn't import;
2. the block2 modules alone, with `KMP_DUPLICATE_LIB_OK=TRUE`. A `--junit-xml` report gets
   `-block2` before its `.xml`, so `--junit-xml=pytest.xml` gives `pytest.xml` and
   `pytest-block2.xml`.

A path or a node ID goes only to the process that runs its module. The recipe fails if either
process fails. The variable `EXA_DMRG_BLOCK2_TESTS` (`exclude` or `only`) selects the modules of
each process. A plain `pytest` on macOS skips the block2 modules, unless `KMP_DUPLICATE_LIB_OK` is
set. On Linux, block2 and the engine share the system's runtime, and `just test` runs one process.

Below we present some technical aspects of testing. The list is by no means
complete and if you're interested, please check the [pytest documentation].

## General rules

There are several simple rules that should be followed in order for unit testing to serve its purpose:

1. Unit tests should test single functionality in a meaningful way,
2. All public methods should have their own tests,
3. All lines should be tested by at least one test ([code coverage]), and
4. Tests should be as fast as possible (yet meaningful)

The last point is particularly important as all tests are performed on the
continuous integration (CI) service, on which we have large, yet limited number
of computational resources available.

Furthermore, having too many slow tests prohibits effective refactoring and
optimization.
On the other hand, speed is not the main factor: if you see that increasing time
is essential for making good tests, feel free to write such a test (but mark it
as slow as explained below).
In any case, a single test should not take more than a few seconds. Ideally one
test case should run in a fraction of a second.

## Test tiers

`test.yml` runs the tests in two tiers: a fast one on pull requests, and the full matrix before a change reaches `main`.

* **fast**: Python 3.11 and 3.14 (the oldest and the newest supported), on Linux x86_64 and aarch64 (the platforms are the test of compiled code);
* **full**: every supported Python (3.11 to 3.14) on Linux x86_64 and aarch64, and Python 3.14 on macOS arm64, whose wheels are released too.

The C++ tests (`just test-cpp`) run once per runner, in the job of Python 3.14, in the build tree of
the extension that its Python tests use.

| Event | Tier |
|---|---|
| Pull request | fast |
| Merge queue, release tag | full |
| By hand | the input `tier`, `full` by default |
| Every night, on `main` | full |
| Push to `main` | fast with a merge queue, else full |

The merge queue runs the full tier on top of `main` before it merges a pull request, so a pull request needs only the fast tier.
After the merge, `main` runs the fast tier: it fills the caches that the pull requests read, and publishes its results.
Without a merge queue rule on `main`, or when GitHub doesn't answer, a push to `main` runs the full tier: the [next steps](next-steps.md) turn the queue on.

To run the full tier on a branch, use **Actions → Test exa-dmrg → Run workflow**, or:

```bash
gh workflow run test.yml --ref my-branch -f tier=full
```

To change a tier, edit the matrices at the top of the script of the job `plan` in `test.yml`.

### What a pull request runs

A pull request gets the checks that are quick, and the slow ones only where they can say
something new:

| | Pull request based on `main` or `release/X.Y` | Stacked pull request | Merge queue |
|---|---|---|---|
| Lint, the tests of the fast tier | yes | yes | full tier |
| Tests on a GPU (`test.yml`) | when the GPU code changes | no | when the GPU code changes |
| Sanitizers, clang-tidy (`qa.yml`) | when the C++ code changes | no | no |
| SonarQube (`qa.yml`) | when the Python code changes | no | no |
| Coverage (`qa.yml`) | no | no | no: on `main` after the merge |
| Wheels (`build.yml`) | the CPU and the cu12 wheel of x86-64 Linux, and the cu12 wheel on a GPU, when the packaging changes | no | all seven, and both CUDA wheels on a GPU |

A stacked pull request, whose base is another pull request's branch, gets the slow checks
once its base changes to `main`, when the pull request below it is merged: the change of base
starts them, an edit of the title or of the description starts nothing. A
backport, based on a release branch, gets them as a pull request based on `main` does: the
release branches have no merge queue. The nightly run builds every wheel, and the releases
build and test them all again.

The nightly run (02:23 UTC) uses CI minutes. GitHub stops the scheduled workflows of a public repository after 60 days without activity.

Every job has a time limit (`timeout-minutes`). The test jobs have 30 minutes. Raise the limit of `test` in `test.yml` if your tests need more.

<<<<<<< HEAD:docs/developer-guide/testing.md
=======
### Compilation caches

The jobs that compile the engine (the tests of `test.yml`, the sanitizers and the coverage of
`qa.yml`, the wheels of `build-dist.yml`) cache their compilations with ccache, through the
action `.github/actions/ccache`. A job restores the newest cache of its name before it builds, and
compiles only what changed since; at the end it prints the hit rate in the log and in the
summary of the run.

* **Who saves:** only `main`, on its pushes and in the nightly run. The GPU job doesn't run on a
  push to `main` that the merge queue tested, so its cache comes from the nightly run and the runs
  started by hand on `main`. A pull request or the merge
  queue reads the caches of `main` and saves none, since the caches of the repository share
  10 GB.
* **One entry per job:** after a finished build, a job evicts what the build didn't use before it
  saves; after a failed one it keeps what it restored too, and it saves nothing when nothing
  compiled. Then it deletes the entry it replaces, which needs `actions: write`. The wheel jobs
  can't delete (`deploy.yml` runs them too and grants no such permission): the job
  `prune-ccache` of `build.yml` does it after them, and fails when it can't.
* **Separate caches:** the sanitizer, TSan, coverage and GPU builds have caches of their own,
  since their flags differ. The tests of `test.yml` have two per runner, since the engine doesn't
  depend on the Python: one for the Python that builds the C++ tests too (3.14), one for the
  others. The key adds the runner's operating system and architecture.
* **Releases:** a run on a tag skips the action and sets no compiler launcher, so no entry
  written by another run reaches a release.
* **The ccache:** on Linux, ccache's own static build, of the version and the checksums pinned in
  `.github/actions/ccache/install-ccache.sh`; on macOS, Homebrew's. To move to a new version,
  verify its archives with minisign as the script says and update both checksums.
* **uv:** the caches of `setup-uv` follow the same rule (`save-cache`), pruned of the wheels
  that uv downloads again from PyPI (`prune-cache`), except for the GPU job's NVIDIA wheels.
  Lint, clang-tidy and the Copilot setup never run on `main` or install few packages: they read
  the entry of the 3.11 job of `test.yml` (same Python, `prune-cache` and no suffix give the
  same key) and save none.
* **Wheels on Linux:** cibuildwheel's container installs the same ccache
  (`tools/cibw/install-deps.sh`) when the launchers come in, and reaches the cache directory of
  the host under `/host` (`[tool.cibuildwheel.linux]` of `pyproject.toml`). The runner prints
  the statistics and trims the cache after the build.
* **OpenBLAS:** the job `build-openblas` of `build-dist.yml` caches the OpenBLAS of the Linux
  wheels under the hash of `tools/cibw/build-openblas.sh` and `tools/cibw/openblas-archive.sh`,
  saved by `main` and restored by the other runs but a release, like the compilations. A new key
  replaces the entry only when a script changes, and GitHub evicts the old one after a week
  unused.

>>>>>>> 57fb632 (build(wheels): 📦 build OpenBLAS 0.3.34 with the kernels of current CPUs for the Linux wheels (#211)):docs/content/docs/developer-guide/testing.mdx
## Coverage

`.github/workflows/test.yml` checks correctness: it runs `just test` (`pytest`) on the matrix of runners and
Python versions. Its `All tests` job is the required check.

The job `coverage` of `.github/workflows/qa.yml` ("Quality Assurance") measures [code coverage]
once, with branch coverage on, on Python 3.14.
From 3.14, coverage.py measures through `sys.monitoring`, much faster than the C tracer of older versions.
To measure on another version, change the `python-version` of the job in `qa.yml`.

The coverage runs on pushes to `main` and on demand (**Actions → Quality Assurance → Run
workflow**): it builds and runs everything instrumented, which takes too long for every push to a
pull request. The merge queue pushes its commit to `main` unchanged, so the run on `main` measures
what the queue tested. The other analyses of QA run on pull requests based on `main` or on
a release branch, and on pushes to `main`. QA isn't a required check: a coverage drop or a finding of the analysis is
a signal for the reviewer.

To measure on your machine, run `just coverage`, the recipe that the job runs: it writes `coverage.xml` and prints the table.
It runs the tests, so extra arguments go to `pytest`.

See the result:

* in the summary of the workflow run, which has a coverage table
* in Codecov, which gets the report of each language from the job, with a flag per language,
  and comments on the pull request ([setup](going-open-source.md))

The C++ code has its own tests in `cpp/tests/`, which `EXA_DMRG_BUILD_TESTS=ON just build` builds in
the build tree of the extension, and `just test-cpp` runs with `ctest`.
The job `coverage` measures the coverage of the C++ code from these tests and the Python tests.
The jobs `asan-ubsan`, `asan-ubsan-python`, `tsan` and `clang-tidy` of `qa.yml` run the sanitizers
and clang-tidy when a pull request changes the C++ code, and `sonarqube` runs SonarQube on the
Python code when it changes. On a pull request, `asan-ubsan` leaves out the C++ tests
labelled `heavy` and ASan's pointer-pair checks; the run on `main` has them.
See [the C++ extension](cpp.md#coverage) and [its sanitizers](cpp.md#sanitizers-and-clang-tidy).

## Technical aspects

### Naming convention

All tests should be placed in the `tests` folder. `pytest` test discovery analyzes the
whole repository looking for Python scripts whose names are of
the form `test_<whatever>.py`.

???+ warning

    You should always run the test scripts as:

    ```bash
    pytest test_<whatever>.py
    ```
    and _never_ as:

    ```bash
    python test_<whatever>.py
    ```
    Running in "isolation" will, in many cases, _not work_ as you'd expect.

All test functions within the files should have names following the pattern
`test_<whatever>`. Optionally, tests can be grouped inside classes whose name
follows the pattern `Test<whatever>`.

### Simple tests

Within a test function, checks are performed using the `assert` statement:

```python
def test_addition():
    assert 2 * 2 == 4
```

The test passes if no error occurred when it was run _and_ all assertions are
satisfied.

If error was the expected behavior, you can use `pytest.raises`:

```python
import pytest


def test_value():
    with pytest.raises(ValueError, match=r"must be \d+$"):
        raise ValueError("value must be 42")
```

The first argument to `pytest.raises` is the exception type. While it can be
omitted, it is bad practice to do so,[^1] as the test will pass for _any_ other
exception that might be raised by the code you are trying to test.

The second argument, `match`, is useful to further _narrow down_ the exception
we are trying to test.  You should pass is a string or a regular expression
(like in the example) to match against the error message reported by the
exception. When trying to test raised standard library exceptions (like
`ValueError` or `TypeError`) it is good practice to also use the `match`
argument to `pytest.raises`.

### The `pytest` command line

`just test` runs the tests in one process. CI runs them in parallel with pytest-xdist,
`-n logical --dist loadscope`: one worker per logical core, and the tests of a module or of a
class on one worker, so that their fixtures run once. You can alter the default behavior of the
`pytest` invocation with command line arguments, which `just test` passes on. Some useful options:

1. `-n logical --dist loadscope` runs the tests in parallel, as CI does. Not on a GPU node: the
   workers would share the GPUs
2. `-x` run `pytest` until first error encountered
3. `-m "not slow"` only run tests not marked as slow.
4. `-m "slow"` only run tests marked as slow.
5. `--durations=[m]` show `m` slowest test durations
6. `--durations-min=[m]` minimal duration in seconds for inclusion in slowest list, defaults to 0.005
7. `-v` run in verbose mode. You can add multiple `v`s to increase the verbosity further
8. `-s` to not capture stdout (not with `-n`). Useful if you are using `print` for debugging

### Marking tests

We may organize tests in our test suite more effectively
by adding _marks_ to them.
Below we present a list of marks which may be particularly useful. All the marks
should be placed right before the method.

1. `@pytest.mark.slow`: indicates that the test function will take a long time
to execute.
1. `@pytest.mark.skip("[Message]")`: skip the test. In place of `[Message]` you
should write the reason why the test is skipped. Please use this mark **only if
absolutely necessary**.
1. `@pytest.mark.parametrize("[varname]", [val1, val2, ...])`: parametrize the
test over different values of the arguments to the test function. See a simple
example below.

```python
import pytest


@pytest.mark.parametrize(
    ("test_input", "expected"),
    [
        ("3+5", 8),
        ("2+4", 6),
        ("6*9", 42),
    ],
)
def test_eval(test_input, expected):
    assert eval(test_input) == expected
```

### Reusing data with test fixtures

Often times you find yourself writing tests that use _the same_ input data to
perform their checks. In order to reduce code duplication, the standard approach
is to use test [fixtures].
It is very easy to create fixtures with `pytest`:

```python
import pytest


@pytest.fixture
def first_entry():
    return "a"
```

and using them is a matter of adding an input argument to your test function:

```python
def test_string(first_entry):
    # Assert
    assert first_entry == "a"
```

Fixtures can be defined in the same file as the test or placed in `conftest.py`
files in the _same_ or _any parent_ folder of the test file.
`conftest.py` files are special files for `pytest`: they are "evaluated" during
test collection, such that any globally defined data is available to the test
functions when they are executed.[^2]

Fixtures can be used as arguments to other fixtures. Also, they can be _scoped_,
to decide _when_ the fixture should be executed.
By default, each fixture is function-scoped and is executed _before_ every test
function that needs it.
However, it's better to execute expensive fixtures fewer times and cache their
result.
This is achieved using the `scope` keyword argument to the the `pytest.fixture`
decorator.  The available scopes are [documented here].

### How to use logging with tests

The `pytest` configuration in `pyproject.toml` sets up the log output format and
level, and keeps live logging off by default, so that local test runs stay quiet:

```toml
[tool.pytest]
log_cli = false
log_cli_level = "INFO"
log_cli_format = "%(asctime)s [%(levelname)s] %(message)s (%(filename)s:%(lineno)s)"
log_date_format = "%Y%m%d %H:%M:%S"
```

The log level is `INFO`. Log records of that level and above are always shown for
failing tests. The CI turns live logs on, so that the logs are printed as the
tests run, by passing `-o log_cli=true` to `pytest`. You can do the same locally:

```bash
just test -o log_cli=true
```

When writing your tests, you might find useful to obtain output to screen to
check what is going on with the code you are trying to test. Traditionally, one
would reach for the `print` function, but we explicitly discourage such uses and
favour the use of logging instead.
Also, while we don't require it, you might want to test the log messages emitted
by your code, which would require _capturing_ the output from the logger within
the test function.

The `caplog` [fixture] from `pytest` comes to the rescue in both cases.
The following example shows how to set the log level for the
`my_package.submodule` logger to `logging.DEBUG`:

```python
import logging


def test_foo(caplog):
    caplog.set_level(logging.DEBUG, logger="my_package.submodule")
```

If the test fails, the output from that logger, including `DEBUG` records, is shown in the captured logs of the test report.
The fixture has attributes `records` and `record_tuples`, which store the data
sent to the logger. These can be used if you want to check that specific log
messages have been emitted by your code.


[pytest documentation]: https://docs.pytest.org
[code coverage]: https://en.wikipedia.org/wiki/Code_coverage
[fixtures]: https://docs.pytest.org/en/stable/explanation/fixtures.html#
[^1]: luckily, Ruff will flag this bad practice.
[^2]: this is why you should _never_ think of the test scripts as usual Python scripts! Details of how `conftest.py` works can be found [here](https://docs.pytest.org/en/stable/reference/fixtures.html#conftest-py-sharing-fixtures-across-multiple-files). As a corollary to this, never add the boilerplate:
```python
if __name__ == "__main__":
```
to the bottom of the test file. You can execute any test through `pytest` by simply _selecting_ it with the `-k` flag.
[documented here]: https://docs.pytest.org/en/stable/how-to/fixtures.html#fixture-scopes
[fixture]: https://docs.pytest.org/en/stable/how-to/logging.html
