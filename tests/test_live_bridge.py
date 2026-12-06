import io, json, unittest
from unittest.mock import Mock
import numpy as np
from bridge.runner import run
from bridge.schema import validate, pixels, normalized

class Tests(unittest.TestCase):
    def test_loop(self):
        g = Mock()
        a = np.zeros((900,1600,3), np.uint8)
        a[:,800:] = 255
        g.screenshot.return_value = a
        log = io.StringIO()
        def decide(o, frame):
            return dict(id=o["id"], **(dict(op="tap",xy=[5,6]) if not o["previous"]
                        else dict(op="drag",xy=[7,8],to=[9,10])))
        run(g, lambda:None, [("skip",lambda *_:None),("test",decide)],2,1,"train",log,0)
        g.tap.assert_called_once_with(5,6)
        g.drag.assert_called_once_with(7,8,9,10)
        rows = list(map(json.loads,log.getvalue().splitlines()))
        self.assertEqual(rows[4]["observation"]["previous"]["action"],rows[3]["decision"])

    def test_invalid(self):
        for id_,xy in [("old",[1,2]),("now",[1600,0]),("now",[1550,50]),("now",[True,2])]:
            with self.assertRaises(ValueError):
                validate(dict(id=id_,op="tap",xy=xy),"now",(1600,900))

    def test_preview(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from tests.fake_game import FakeGame
        g = Mock(wraps=FakeGame())
        log = io.StringIO()
        def propose(o, b):
            return dict(id=o["id"], op="drag", xy=[10,10], to=[100,100])
        with TemporaryDirectory() as tmp:
            run(g, lambda: None, [("first", propose)], 1, 1, "probe", log, 0,
                preview=True, frames=Path(tmp))
            rows = list(map(json.loads, log.getvalue().splitlines()))
            self.assertTrue((Path(tmp)/rows[0]["observation"]["frame"]).is_file())
            self.assertEqual(rows[1]["proposal"]["op"], "drag")
            self.assertEqual(rows[2]["decision"]["op"], "wait")
        g.tap.assert_not_called()
        g.drag.assert_not_called()

    def test_coordinates(self):
        self.assertEqual(pixels(*normalized([1500,800],(1600,900)),(1600,900)), [1500,800])
        with self.assertRaises(ValueError):
            validate(dict(id="x",op="tap",xy=pixels(.82,.95,(1600,900))), "x",(1600,900))

    def test_popup(self):
        from tests.fake_game import FakeGame
        game = FakeGame()
        template = game.screenshot()[150:400,100:400].copy()
        with self.assertRaisesRegex(RuntimeError, "Popup"):
            run(game, lambda:None, [], 1, 1, "probe", io.StringIO(), 0,
                popups=[("test",template)])

    def test_native_frames_and_actions(self):
        from bridge.env import TrickyDoorsEnv
        for w,h in [(1920,1080),(1280,720)]:
            g = Mock()
            b = np.zeros((h,w,3),np.uint8)
            b[:,::2] = 255
            g.screenshot.return_value = b
            env = TrickyDoorsEnv(g, lambda: None, delay=0)
            obs, frame = env.reset()
            np.testing.assert_array_equal(frame,b)
            self.assertEqual(obs["size"], [w,h])
            self.assertEqual(obs["version"], 2)
            for p,uv in zip(obs["candidates"],obs["candidates_uv"]):
                self.assertEqual(pixels(*uv,obs["size"]),p)
            for bad in ([w,h-1],pixels(.82,.95,obs["size"])):
                with self.assertRaises(ValueError):
                    env.step(dict(id=obs["id"],op="tap",xy=bad))
            env.step(dict(id=obs["id"],op="drag",xy=[10,10],to=[w-1,h-1]))
            g.drag.assert_called_once_with(10,10,w-1,h-1)
            g.screenshot.return_value = b[:-1]
            with self.assertRaisesRegex(RuntimeError, "size changed"):
                env.read()
