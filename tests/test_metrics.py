import csv
import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from bridge.runner import run
from evaluation.metrics import measure, current
from experiments.demo import decide
from solvers.chips import CROSSED, chip_plan, _distances
from solvers.queens import solve
from tests.fake_game import FakeGame


class MetricsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def read(self, folder, table):
        with (folder / (table + ".csv")).open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    def simulate(self, preview):
        with measure("live", self.root) as session:
            run(FakeGame(), lambda: None, [("demo", decide)], 2, 1, "probe",
                io.StringIO(), delay=0, preview=preview, simulated=True)
        self.assertIsNone(current())
        with zipfile.ZipFile(session.folder/"metrics.xlsx") as z:
            self.assertIsNone(z.testzip())
            self.assertIn("xl/charts/chart1.xml", z.namelist())
        self.assertTrue((session.folder/"decisions.svg").exists())
        return session.folder

    def test_apply_and_preview(self):
        first = self.simulate(True)
        second = self.simulate(False)
        self.assertNotEqual(first, second)
        self.assertEqual(self.read(first, "actions")[0]["count"], "0")
        self.assertEqual(self.read(first, "decisions")[0]["executed"], "wait")
        self.assertEqual(self.read(second, "actions")[0]["count"], "2")
        self.assertEqual(len(self.read(second, "inputs")), 2)

    def test_solvers(self):
        _distances.cache_clear()
        with measure("solve", self.root) as session:
            for _ in range(2):
                self.assertEqual(len(chip_plan(".OGBPY", edges=CROSSED)), 11)
            solve({1:4, 7:7}, set())
        self.assertEqual([r["cache_hit"] for r in self.read(session.folder,"chips")], ["False","True"])
        self.assertEqual(sum(int(r["states"]) for r in self.read(session.folder,"layers")), 360)
        self.assertEqual(self.read(session.folder,"queens")[0]["solutions"], "2")

    def test_error_still_exports(self):
        with self.assertRaises(RuntimeError):
            with measure("live", self.root) as session:
                raise RuntimeError("test")
        stats = {v["metric"]:v["value"] for v in self.read(session.folder,"summary")}
        self.assertEqual(stats["status"], "RuntimeError")

    def test_cancel_before_input(self):
        with patch.dict("os.environ", TRICKY_STOP_FILE=str(self.root)):
            with measure("live", self.root) as session:
                run(FakeGame(), lambda: None, [("demo", decide)], 2, 1, "probe",
                    io.StringIO(), delay=0, simulated=True)
        self.assertTrue(session.meta["interrupted"])
        self.assertFalse(session.tables["Inputs"])
