import os
import unittest
from unittest.mock import patch
import numpy as np

from evaluation.compare_chips import compare, run
from experiments import case_memory as cases, local_hybrid as local


class Experiments(unittest.TestCase):
    def test_replicate(self):
        results = list(compare())
        self.assertEqual(len(results), 2880)
        for method, solved in [('greedy',19), ('memory',99), ('bfs',720)]:
            self.assertEqual(sum(r[2] for r in results if r[1]==method), solved)
        self.assertEqual(run('P.OYGB','bfs'), (1,13,0))

    def test_isolation(self):
        for ep, split in [(1,'eval'),(10,'probe'),(1,'train')]:
            self.assertIsNone(cases.decide(dict(episode=ep,split=split), None))

    def test_visual_retrieval(self):
        b = np.zeros((180,320,3),np.uint8)
        example = (*cases.describe(b),.3,.5,True,'abc/1')
        match = cases.select([example],set(),b)
        self.assertIsNotNone(match)
        self.assertIsNone(cases.select([example],{match[-1]},b))
        self.assertIsNone(cases.select([example],set(),255-b))

    @patch.dict(os.environ, TRICKY_VLM='0', TRICKY_NO_PERSIST='1')
    def test_no_hud(self):
        b = np.zeros((180,320,3),np.uint8)
        for i in range(5):
            act = local.decide(dict(id=f'blocked/{i}'), b)
            self.assertEqual(act['op'], 'wait' if i<4 else 'stop')

    @patch.dict(os.environ, TRICKY_VLM='0', TRICKY_NO_PERSIST='1')
    def test_stalled_overlay(self):
        b = np.zeros((180,320,3),np.uint8)
        b[163:177,290:303,0] = 255
        local._session = "stalled"
        local._recent.clear()
        local._recent.extend([(10,20)]*5)
        obs=dict(id='stalled/6',size=[320,180],previous=dict(change=.005,
                 action=dict(id='stalled/5',op='tap',xy=[20,20])))
        self.assertEqual(local.decide(obs,b)['xy'],[296,170])
