import unittest
import numpy as np
from experiments import trajectory as tr


class Paths(unittest.TestCase):
    def test_loop(self):
        states = np.zeros((4,90,160,3),np.float32)
        states[1] += 50
        states[3] += 128
        taps = np.ones((4,2)) * .25
        self.assertEqual(list(tr.compress(states,taps)),[2,3])
        taps[1]=[.45,.93]
        self.assertEqual(list(tr.compress(states,taps)),[0,1,2,3])

    def test_inventory(self):
        states = np.zeros((3,90,160,3),np.float32)
        states[1] += 50
        states[2,80:88,46:55] += 30
        self.assertEqual(list(tr.compress(states,np.zeros((3,2)))),[0,1,2])

    def test_unknown(self):
        states = np.zeros((1,90,160,3),np.float32)
        model = tr.VisualPath(states,[[.1,.1]],["demo"])
        self.assertIsNone(model.propose(states[0]+100))
        self.assertEqual(model.cursor,0)
        self.assertEqual(model.propose(states[0])[1],"demo")
        self.assertIsNone(model.propose(states[0]))

    def test_eval_excluded(self):
        self.assertIsNone(tr.decide(dict(episode=5,split="eval"),None))
        self.assertIsNone(tr.decide(dict(episode=10,split="probe"),None))

    def test_overlay(self):
        frame = np.zeros((900,1600,3),np.uint8)
        self.assertIsNone(tr.overlay_recovery(frame))
        frame[826:875,1452:1510,0] = 255
        self.assertEqual(tr.overlay_recovery(frame),(1481/1600,850/900))
        frame[207:480,638:962,2] = 85
        self.assertEqual(tr.overlay_recovery(frame),(.5,.45))
    def test_realignment_is_bounded(self):
        states = np.zeros((2,90,160,3),np.float32)
        states[1] += 80
        model = tr.VisualPath(states,np.zeros((2,2)),["start","next"])
        for _ in range(3):
            self.assertEqual(model.propose(states[0])[1],"start")
        self.assertIsNone(model.propose(states[0]))
        self.assertEqual(model.propose(states[1])[1],"next")
