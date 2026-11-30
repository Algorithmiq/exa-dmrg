# Copyright 2026 Algorithmiq
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The size of a CUDA build's job pool (tools/build_jobs.py)."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "build_jobs.py"
GIB = 1 << 30


def _load():
    spec = importlib.util.spec_from_file_location("build_jobs", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    # dataclasses look the module up while it runs
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(SCRIPT.exists(), "a checkout with tools/")
class TestBuildJobs(unittest.TestCase):
    def setUp(self):
        self.m = _load()

    def test_mem_available(self):
        meminfo = "MemTotal:       16384000 kB\nMemAvailable:    8192000 kB\n"
        self.assertEqual(self.m.mem_available(meminfo), 8192000 * 1024)
        self.assertIsNone(self.m.mem_available("MemTotal: 1 kB\n"))

    def test_the_memory_cgroup_of_v1_wins_over_the_unified_one(self):
        self.assertEqual(self.m.memory_cgroup("0::/user.slice\n"), (2, "/user.slice"))
        self.assertEqual(
            self.m.memory_cgroup("0::/user.slice\n4:memory:/slurm/job_1\n"),
            (1, "/slurm/job_1"),
        )
        self.assertIsNone(self.m.memory_cgroup("3:cpu:/x\n"))

    def test_cgroup_mount(self):
        mountinfo = (
            "30 25 0:26 / /sys/fs/cgroup rw,nosuid - cgroup2 cgroup2 rw\n"
            "31 25 0:27 / /sys/fs/cgroup/memory rw - cgroup cgroup rw,memory\n"
        )
        self.assertEqual(self.m.cgroup_mount(mountinfo, 2), ("/", "/sys/fs/cgroup"))
        self.assertEqual(
            self.m.cgroup_mount(mountinfo, 1), ("/", "/sys/fs/cgroup/memory")
        )

    def test_cgroup_directories_climb_to_the_mount(self):
        directories = self.m.cgroup_directories("/sys/fs/cgroup", "/", "/a/b")
        self.assertEqual(
            directories,
            [
                Path("/sys/fs/cgroup/a/b"),
                Path("/sys/fs/cgroup/a"),
                Path("/sys/fs/cgroup"),
            ],
        )
        self.assertEqual(self.m.cgroup_directories("/sys/fs/cgroup", "/c", "/a"), [])

    def test_the_tightest_cgroup_sets_the_room(self):
        files = {
            "/cg/job/memory.max": f"{8 * GIB}\n",
            "/cg/job/memory.current": f"{3 * GIB}\n",
            "/cg/job/memory.stat": f"inactive_file {1 * GIB}\n",
            "/cg/memory.max": "max\n",
        }
        found = self.m.cgroup_usable(
            [Path("/cg/job"), Path("/cg")], 2, lambda path: files.get(str(path))
        )
        # the inactive page cache is reclaimable: 8 - (3 - 1) GiB
        self.assertEqual(found.usable, 6 * GIB)
        self.assertEqual(found.limit, 8 * GIB)

    def test_usable_memory_is_the_smallest_figure(self):
        found = self.m.usable_memory(
            f"MemAvailable: {4 * GIB // 1024} kB\n",
            "0::/job\n",
            "30 25 0:26 / /cg rw - cgroup2 cgroup2 rw\n",
            lambda path: {
                "/cg/job/memory.max": f"{8 * GIB}",
                "/cg/job/memory.current": "0",
            }.get(str(path)),
        )
        self.assertEqual(found.usable, 4 * GIB)

    def test_at_least_one_job(self):
        self.assertEqual(self.m.build_jobs(100, 2240), 1)
        self.assertEqual(self.m.build_jobs(22400, 2240), 10)


if __name__ == "__main__":
    unittest.main()
