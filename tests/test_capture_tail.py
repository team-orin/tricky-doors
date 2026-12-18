import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from experiments.trajectory import train


class CaptureTailTests(unittest.TestCase):
    def read(self, tail):
        first = {"observation": {"episode": 1, "timestamp": 1, "frame": "frames/one.jpg"}}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "run.jsonl").write_text(json.dumps(first) + "\n" + tail, encoding="utf-8")
            return train(root, 1)

    def test_interrupted_tail(self):
        states, taps, ids = self.read('{"observation":')
        self.assertEqual((len(states), len(taps), len(ids)), (0, 0, 0))

    def test_invalid_middle_event(self):
        with self.assertRaises(json.JSONDecodeError):
            self.read('{"broken":\n{}\n')

