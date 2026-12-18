import unittest
from solvers.search import shortest_path, breadth_first
from solvers.maze import solve


class SearchTests(unittest.TestCase):
    def test_cycle_and_tie(self):
        graph = {0: [('x', 1), ('y', 2)], 1: [('back', 0), ('a', 3)], 2: [('b', 3)], 3: []}
        self.assertEqual(shortest_path(0, graph.get, lambda x: x == 3), ['x','a'])
        self.assertIsNone(shortest_path(0, graph.get, lambda x: x == 4))
        self.assertEqual(shortest_path(0, graph.get, lambda x: x == 0), [])
        self.assertEqual([d for _,d,_ in breadth_first(0, graph.get)], [0,1,1,2])

    def test_maze(self):
        self.assertEqual(solve(['S.G']), ['R','R'])
        self.assertEqual(solve(['S.G.'], 'slide'), ['R'])
        self.assertIsNone(solve(['S#G']))
