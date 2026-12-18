import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from bridge.chip_demo import render, verify
from evaluation.episode_score import audit_targets, score
from solvers.chips import GOAL, chip_plan, move
from models.apartment import SLOTS


def synthetic(state, index, slot=None):
    hsv = np.zeros((360, 640, 3), np.uint8)
    hues = dict(G=60, B=104, Y=30, O=10, P=142)
    for (x, y), color in zip(SLOTS, state):
        if color != ".":
            hsv[y-14:y+14, x-14:x+14] = hues[color], 255, 255
    obs = dict(id=str(index), size=[640, 360], episode=1)
    action = dict(id=str(index), op="stop")
    if slot is not None:
        action.update(op="tap", xy=list(SLOTS[slot]))
    return obs, cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), action


class CourseDemo(unittest.TestCase):
    def test_replay(self):
        rows = [synthetic(move(GOAL, 0), 0, 3), synthetic(GOAL, 1)]
        frames = list(verify(rows))
        self.assertEqual([f[2] for f in frames], [[3], []])
        for frame in frames:
            self.assertEqual(render(*frame).shape, (738, 1152, 3))
        for invalid in ([], rows[:1], rows[::-1], rows + rows, rows[:1] * 2):
            with self.assertRaises(ValueError):
                list(verify(invalid))
        rows[0][2]["xy"] = list(SLOTS[1])
        with self.assertRaises(ValueError):
            list(verify(rows))

    def test_alternative_goal(self):
        self.assertEqual(chip_plan(GOAL, move(GOAL, 5)), [5])
        with self.assertRaises(ValueError):
            move(GOAL, 2)
        with self.assertRaises(ValueError):
            chip_plan("GGY.OP")

    def test_target_coverage(self):
        with tempfile.TemporaryDirectory() as root:
            for i, split in enumerate(("train", "eval", "eval"), 1):
                (Path(root) / f"episode-{i}.split").write_text(split)
            targets = audit_targets(Path(root))
        row = dict(episode=2, split="eval", start=0, percent=12, evidence="menu")
        self.assertEqual(targets, {2, 3})
        with self.assertRaises(ValueError):
            score([row], targets)
        self.assertEqual(score([row, dict(row, episode=3, percent=0)], targets)["mean_percent"], 6)
        with self.assertRaisesRegex(ValueError, r"development marked eval \[3\]"):
            score([row, dict(row, episode=3, split="guided")], targets)
        for split in ("guided", "train", "eval"):
            with self.assertRaises(ValueError):
                score([row, dict(row, split=split)])
        for change in (dict(start=False), dict(evidence=" "), dict(percent=float("nan"))):
            with self.assertRaises(ValueError):
                score([dict(row, **change)])
