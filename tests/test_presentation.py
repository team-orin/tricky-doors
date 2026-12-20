import base64
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2

from bridge.runner import run
from evaluation.metrics import measure
from experiments.demo import decide
from tests.fake_game import FakeGame


class PresentationTests(unittest.TestCase):
    def test_report(self):
        from models import vlm_agent
        from perception import ocr

        def policy(obs, frame):
            encoded = base64.b64encode(cv2.imencode(".jpg", frame)[1]).decode()
            with patch.object(vlm_agent, "_gemini_request", return_value={}), \
                 patch.object(vlm_agent, "_active_model_chain", return_value=[("test", None)]), \
                 patch.object(ocr._WORKER, "recognize_bgr", return_value="12</script>34"):
                vlm_agent._call_gemini("fake_secret", "test", encoded, "fake_prompt", [encoded])
                ocr.read_text(frame)
            return decide(obs, frame)

        with tempfile.TemporaryDirectory() as tmp, patch("evaluation.presentation.RESERVE", 0):
            with measure("live", tmp, presentation=True, episode=1, mock=True, version="test") as session:
                run(FakeGame(), lambda: None, [("demo", policy)], 2, 1, "probe",
                    io.StringIO(), delay=0, simulated=True)
                session.meta["interrupted"] = True
            folder = session.folder
            html = (folder/"presentation.html").read_text(encoding="utf8")
            self.assertNotIn("fake_secret", html)
            self.assertNotIn("fake_prompt", html)
            self.assertNotIn("12</script>", html)
            report = json.loads((folder/"presentation.json").read_text(encoding="utf8"))
            self.assertEqual(report["stats"]["status"], "interrupted")
            row = report["rows"][0]
            self.assertEqual(len(row["vlm"]), 2)
            self.assertEqual(row["ocr"], ["12</script>34"])
            for path in [row["strip"], row["before"], row["target"], row["after"], *row["vlm"],
                         "dashboard.html", "metrics.xlsx", "heatmap.png", "screenshots/1-target.jpg"]:
                self.assertTrue((folder/path).is_file(), path)
            cap = cv2.VideoCapture(str(folder/"replay.mp4"))
            try:
                self.assertTrue(cap.read()[0])
                self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 4)
            finally:
                cap.release()

    def test_low_disk(self):
        with tempfile.TemporaryDirectory() as tmp, patch("evaluation.presentation.RESERVE", 10**20):
            with measure("live", tmp, presentation=True) as session:
                run(FakeGame(), lambda: None, [("demo", decide)], 1, 1, "probe",
                    io.StringIO(), delay=0, simulated=True)
            self.assertTrue(session.gallery.stopped)
            self.assertTrue((session.folder/"metrics.xlsx").exists())
            self.assertFalse((session.folder/"replay.mp4").exists())


    @unittest.skipUnless(__import__("sys").platform == "win32", "Windows game interface")
    def test_mouse_stop(self):
        import os
        import main
        from interface.windows_game import AgentInterrupted
        with (tempfile.TemporaryDirectory() as tmp,
              patch.dict(os.environ, TRICKY_METRICS_DIR=tmp, TRICKY_DASHBOARD_OPEN="0"),
              patch("interface.windows_game.WindowsGame") as game,
              patch("interface.windows_game.user32") as ui,
              patch("subprocess.check_output", return_value=b"123"),
              patch("bridge.runner.run", side_effect=AgentInterrupted("mouse moved")),
              patch("sys.argv", ["main.py","live","--presentation","--episode","1",
                                 "--policy","experiments.demo:decide","--out",tmp])):
            ui.IsIconic.return_value = False
            game.return_value._client_rect.return_value = (0,0,1920,1080)
            main.main()
            game.return_value.sct.close.assert_called_once()
            path = next(Path(tmp).glob("*/presentation.json"))
            info = json.loads(path.read_text(encoding="utf8"))
            self.assertEqual(info["stats"]["interrupt_reason"], "mouse moved")
            self.assertEqual(info["stats"]["status"], "interrupted")
