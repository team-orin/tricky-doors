import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from bridge.runner import run
from evaluation.metrics import measure
from perception.completion import confirm, matches
from tests.fake_game import FakeGame


def decide(obs, frame):
    return {"id": obs["id"], "op": "tap", "xy": [450, 650]}


class EndTests(unittest.TestCase):
    def test_titles(self):
        for title in ("EPISODE COMPLETED!", "Episode 1 complete", "Bölüm tamamlandı!",
                      "Tebrikler! Bölümü başarıyla tamamladınız.", "You escaped the apartment!"):
            self.assertTrue(matches(title), title)
        for title in ("100%", "Congratulations!", "Puzzle completed", "Complete the episode",
                      "Episode not completed", "Episode 1", "Tebrikler", "Bölüm 1 %100"):
            self.assertFalse(matches(title), title)

    def test_transient(self):
        with patch("perception.completion.detected", side_effect=[True, False]):
            self.assertIsNone(confirm(None, lambda: None))

    def exercise(self, results, taps):
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", TRICKY_DASHBOARD_OPEN="0"):
            game = FakeGame()
            with patch.object(game, "tap", wraps=game.tap) as tap, \
                 patch("perception.completion.detected", side_effect=results), \
                 measure("live", Path(tmp), presentation=True, episode=1, version="test", apply=True) as m:
                run(game, lambda: None, [("demo", decide)], 1, 1, "probe", io.StringIO(), delay=0)
            self.assertEqual(tap.call_count, taps)
            stats = json.loads((m.folder/"presentation.json").read_text("utf8"))["stats"]
            if not results[-1]:
                self.assertFalse((m.folder/"final.png").exists())
                self.assertNotIn("completion_s", stats)
                return
            self.assertEqual(stats["status"], "completed")
            self.assertGreaterEqual(stats["completion_s"], 0)
            self.assertEqual(m.tables["Episodes"][0]["percent"], 100)
            img = cv2.imdecode(np.frombuffer((m.folder/"final.png").read_bytes(), np.uint8), 1)
            self.assertTrue(np.array_equal(img, game.screenshot()))
            self.assertIn("final.png", (m.folder/"presentation.html").read_text("utf8"))
            self.assertIn("completion_s", (m.folder/"analysis_session.csv").read_text("utf8"))

    def test_before_policy(self):
        self.exercise([True, True], 0)

    def test_during_policy(self):
        self.exercise([False, True, True], 0)

    def test_last_step(self):
        self.exercise([False, False, True, True], 1)

    def test_budget_is_not_completion(self):
        self.exercise([False, False, False], 1)

