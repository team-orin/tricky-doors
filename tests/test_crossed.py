import unittest
from itertools import permutations

from solvers.chips import CROSSED, GOAL, chip_plan, move


class CrossedTests(unittest.TestCase):
    def test_live_start(self):
        state = ".OGBPY"
        path = chip_plan(state, edges=CROSSED)
        self.assertEqual(len(path), 11)
        for slot in path:
            state = move(state, slot, CROSSED)
        self.assertEqual(state, GOAL)

    def test_rail_difference(self):
        with self.assertRaises(ValueError):
            move("OPGB.Y", 5, CROSSED)
        self.assertEqual(move("OPGB.Y", 3, CROSSED), "OPG.BY")

    def test_reachable_component(self):
        count = 0
        for sequence in permutations(GOAL):
            state = "".join(sequence)
            try:
                path = chip_plan(state, edges=CROSSED)
            except ValueError as error:
                self.assertIn("unreachable", str(error))
                continue
            for slot in path:
                state = move(state, slot, CROSSED)
            self.assertEqual(state, GOAL)
            count += 1
        self.assertEqual(count, 360)

