import unittest
import numpy as np
from graphlib import CycleError
from solvers.islands import panels, mills, bridges, bird_dials
from experiments import coverage_search

class Islands(unittest.TestCase):
    def test_counts(self):
        plans=panels.plans(panels.CHEST,(10,10),(3,3,3,3,3))
        self.assertEqual(len(plans),13)
        self.assertEqual(plans[0][0],7)
        self.assertIn((1,2,2,1,2),[p[1] for p in plans])
        self.assertFalse(panels.plans(panels.CHEST,(99,99),(3,)*5))

    def test_rails(self):
        pos=mills.START.copy()
        edges=mills.rails()
        plan=mills.routes(edges,pos,mills.GOAL)
        self.assertEqual(len(plan),24)
        for name,a,b in plan:
            self.assertEqual(a,pos[name])
            self.assertEqual(edges[a],b)
            self.assertNotIn(b,pos.values())
            pos[name]=b
        self.assertEqual(pos,mills.GOAL)

    def test_blocked_rail(self):
        with self.assertRaises(ValueError):
            mills.routes({0:1},{'a':0},{'a':2})
        with self.assertRaises(CycleError):
            mills.routes({0:1,1:0},{'a':0,'b':1},{'a':1,'b':0})

    def test_bridges(self):
        paths,n=bridges.solve(bridges.PAIRS,bridges.BRIDGES)
        used=set()
        for p,(a,b) in zip(paths,bridges.PAIRS):
            self.assertEqual((a,b),(p[0],p[-1]))
            for u,v in zip(p,p[1:]):
                self.assertEqual(sum(abs(i-j) for i,j in zip(u,v)),1)
            for j,point in enumerate(p):
                direction=None
                if point in bridges.BRIDGES:
                    direction=next(k for k in range(2) if p[j-1][k]==p[j+1][k])
                self.assertNotIn((point,direction),used)
                used.add((point,direction))
        self.assertEqual(len(paths),5)
        self.assertLess(n,200000)

    def test_crossing(self):
        cross=[((0,1),(2,1)),((1,0),(1,2))]
        self.assertIsNone(bridges.solve(cross,set(),3)[0])
        self.assertTrue(bridges.solve(cross,{(1,1)},3)[0])

    def test_pointer(self):
        for n in range(1,10):
            b=np.zeros((450,800,3),np.uint8)
            for i in range(3):
                x,y=bird_dials.point(i,n,29)
                b[y-2:y+3,x-2:x+3]=220
            self.assertEqual(bird_dials.read(b),(n,n,n))
        self.assertEqual(len(set(bird_dials.order((1,2,3)))),124)

    def test_mask(self):
        b=np.zeros((450,800,3),np.uint8)
        plan=coverage_search.choose_targets(b,[(30,55)],blacklist=[(0,0,100,380)])
        self.assertTrue(plan)
        self.assertTrue(all(x>=100 and 45<=y<381 for x,y in plan))
