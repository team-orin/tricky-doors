import unittest
from itertools import permutations
from unittest.mock import patch
import numpy as np
from models import apartment as apt, escape
from solvers import copper

class Apartment(unittest.TestCase):
    def test_exhaustive(self):
        distances = []
        for seq in permutations('GBY.OP'):
            path = apt.chip_plan(''.join(seq))
            s = list(seq)
            for i in path:
                j = s.index('.')
                self.assertIn(tuple(sorted((i,j))),{(0,1),(0,2),(1,2),(0,3),(1,4),(3,5),(4,5)})
                s[j],s[i] = s[i],s[j]
            self.assertEqual(''.join(s),'GBY.OP')
            distances.append(len(path))
        self.assertEqual((len(distances),max(distances)),(720,34))
        self.assertEqual(len(apt.chip_plan('P.OYGB')),13)

    def test_pipeline(self):
        grid = ['-||-|cVba','b|cVV|b-a','|Vc-|cVcb','b|--||-|a']
        for distance in range(24,-1,-1):
            path=copper.plan(grid)
            self.assertEqual(len(path),distance)
            if path:
                x,y=path[0]
                tile=grid[y][x].translate(str.maketrans('-|abcd','|-bcda'))
                grid[y]=grid[y][:x]+tile+grid[y][x+1:]
        self.assertIsNone(copper.plan(['V','V']))

    def test_inventory(self):
        self.assertEqual(escape.plan({'knife','kettle','key','frozen'}),['knife','kettle','key'])
        self.assertEqual(escape.plan({'key','thawed'}),['key'])
        self.assertIsNone(escape.plan({'key','frozen'}))

    def test_scope(self):
        b=np.zeros((900,1600,3),np.uint8)
        for policy in (apt.decide, escape.decide):
            self.assertIsNone(policy({'episode':1},b))
            self.assertIsNone(policy({'episode':2},b))
        with patch.object(apt,'choose',return_value=('chips',(320,180))):
            self.assertEqual(apt.decide(dict(episode=1,id='x',size=[1920,1080]),b)['xy'],[960,540])

