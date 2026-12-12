"""Run from the repository root with python3 -m unittest qwen4.tests.test_swift_memory."""

import tempfile
import unittest
from pathlib import Path

from qwen4.swift_memory import GIB, headroom


class SwiftMemory(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.proc = Path(work.name) / "proc"
        self.root = Path(work.name) / "cgroup"
        (self.proc / "self").mkdir(parents=True)
        (self.proc / "meminfo").write_text(f"MemAvailable: {36 * GIB // 1024} kB\n")
        (self.proc / "self/cgroup").write_text("0::/user/agent\n")
        (self.root / "user/agent").mkdir(parents=True)
        (self.root / "user/agent/memory.max").write_text("max\n")

    def limit(self, group, used):
        (group / "memory.max").write_text(str(46 * GIB))
        (group / "memory.current").write_text(str(used * GIB))
        (group / "memory.stat").write_text(
            f"inactive_file {5 * GIB}\nfile_dirty {GIB}\nfile_writeback {GIB}\n"
        )

    def test_parent_limit_and_dirty_pages(self):
        self.limit(self.root / "user", 27)
        self.assertEqual(
            headroom(self.proc, self.root), (22 * GIB, str(self.root / "user"))
        )

    def test_container_root(self):
        (self.proc / "self/cgroup").write_text("0::/\n")
        self.limit(self.root, 32)
        self.assertEqual(headroom(self.proc, self.root), (17 * GIB, str(self.root)))

    def test_host_is_tighter(self):
        self.limit(self.root / "user", 1)
        self.assertEqual(headroom(self.proc, self.root), (36 * GIB, "host"))
