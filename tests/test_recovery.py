import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from bridge.focus import FocusGuard, PauseCancelled, Reobserve
from bridge import runner
from evaluation.metrics import measure
from models import vlm_agent as v, recovery
from tests.fake_game import FakeGame


class RecoveryTests(unittest.TestCase):
    def test_memory(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "graph.json"
            st = v.VLMSession("old", path)
            fp = [0]*64 + [125]*448 + [0]*64
            a = v.VLMScene("S03", fp, "Living Room", True, portals={"S05":[(125,300)]})
            b = v.VLMScene("S08", fp, "Living Room", True, dead_pts=[(41,180)])
            c = v.VLMScene("S05", [100]*576, "Door", True, portals={"S08":[(300,500)]})
            st.scenes = {s.id:s for s in (a,b,c)}
            st.history = [dict(scene="S08", summary="tap (125,300)")]*2
            v._save_memory(st)
            new = v.VLMSession("next", path)
            v._load_memory(new)
            self.assertEqual(set(new.scenes), {"S03","S05"})
            self.assertEqual(new.scenes["S05"].portals, {"S03":[(300,500)]})
            self.assertEqual(new.scenes["S03"].dead_pts, [(41,180)])
            self.assertEqual(new.recovery["S03"], 4)
            room, fresh = v._find_or_create_scene(new, {"scene":fp}, np.ones((60,80,3),np.uint8), (10,10,40,40))
            self.assertFalse(fresh or room.is_modal)
            v._save_memory(new)
            again = v.VLMSession("third", path)
            v._load_memory(again)
            self.assertEqual(new.routes, again.routes)

    def test_loop(self):
        st = v.VLMSession("x")
        scene = v.VLMScene("S00", [], frontier=[("door",120,200), ("lamp",740,420)])
        st.scenes[scene.id] = scene
        obs = {"previous":{"action":{"op":"tap"}, "policy":"models.vlm_agent:decide"}}
        for pt in [(120,200),(500,300),(890,230),(125,215),(490,310),(880,220)]:
            st.last_meta = dict(kind="tap",scene="S00",norm_pt=pt)
            recovery.track(st,obs,scene,0,False)
        self.assertEqual(st.recovery["S00"],4)
        self.assertEqual(recovery.alternative(st,scene,obs,1600,900,lambda x,y:True,[]),(740,420))
        recovery.track(st,obs,scene,1,False)
        self.assertFalse(st.routes or st.recovery)

    def test_no_repetition(self):
        self.assertFalse(recovery.repeated([(i*100,50) for i in range(9)]))
        self.assertTrue(recovery.repeated([(115,250),(735,250),(530,320),(245,350),
                                           (35,450),(415,120),(115,240),(735,240),(530,310)]))


class FocusTests(unittest.TestCase):
    def device(self):
        game = Mock()
        game.hwnd = 7
        game._client_rect.return_value = (0,0,1600,900)
        game.is_alive.return_value = True
        ui = Mock()
        ui.IsIconic.return_value = False
        ui.GetForegroundWindow.return_value = 7
        return game, ui

    def test_background_and_return(self):
        game,ui = self.device()
        with measure("live", persist=False) as m:
            guard = FocusGuard(game,ui,game._client_rect(),m)
            ui.GetForegroundWindow.return_value = 8
            self.assertFalse(guard.cloud_ready())
            ui.GetForegroundWindow.return_value = 7
            with self.assertRaises(Reobserve):
                guard()
            self.assertGreaterEqual(guard.paused,.24)
            self.assertEqual(len(m.tables["Pauses"]),1)
            guard()
            game.focus.assert_not_called()

    def test_cancel_and_exit(self):
        game,ui = self.device()
        m = Mock(meta={}, start=0.)
        m.cancelled.return_value = True
        guard = FocusGuard(game,ui,game._client_rect(),m)
        ui.IsIconic.return_value = True
        with self.assertRaises(PauseCancelled):
            guard()
        game.is_alive.return_value = False
        with self.assertRaises(RuntimeError):
            FocusGuard(game,ui,(),m)()

    @unittest.skipUnless(__import__("sys").platform=="win32", "Windows game")
    def test_discard_decision(self):
        game,ui = self.device()
        fake = FakeGame()
        game.screenshot.side_effect = fake.screenshot
        ids = []
        def policy(obs, bgr):
            ids.append(obs["id"])
            if len(ids)==1:
                ui.GetForegroundWindow.side_effect = iter([8,7,7]+[7]*200)
            return dict(op="tap",xy=[400 if len(ids)==1 else 600,400],id=obs["id"])
        with tempfile.TemporaryDirectory() as tmp, measure("live",persist=False) as m, \
             patch("interface.windows_game.WindowsGame",return_value=game), \
             patch("interface.windows_game.user32",ui), \
             patch("subprocess.check_output",return_value=b"7"), \
             patch("experiments.demo.decide",policy), patch("time.sleep"):
            args=SimpleNamespace(steps=1,split="probe",apply=True,episode=2,policy=["experiments.demo:decide"],
                                 out=Path(tmp),mock=False,frames=False,burst=1)
            runner.execute(args)
            self.assertEqual(len(set(ids)),2)
            game.tap.assert_called_once_with(600,400)
            self.assertEqual(len(m.tables["Decisions"]),1)

