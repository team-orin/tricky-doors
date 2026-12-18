"""Paired closed-loop evaluation on all six-slot boards, with a fixed move cap."""
import csv
from itertools import permutations
from random import Random
from statistics import mean
from solvers.chips import CROSSED, EDGES, GOAL, chip_plan, move


def run(start, method, budget=34, seed=521, edges=EDGES):
    state = start
    rng = Random(str(seed) + start)
    history = {state}
    repeats = 0
    for step in range(budget + 1):
        if state == GOAL or step == budget:
            return int(state == GOAL), step, repeats
        choices = edges[state.index(".")]
        if method == "random":
            slot = rng.choice(choices)
        elif method in ("greedy", "memory"):
            def cost(i):
                successor = move(state, i, edges)
                return (method == "memory" and successor in history,
                        sum(a != b for a, b in zip(successor, GOAL)))
            slot = min(choices, key=cost)
        elif method == "bfs":
            slot = chip_plan(state, edges=edges)[0]
        else:
            raise ValueError(method)
        state = move(state, slot, edges)
        repeats += state in history
        history.add(state)


def compare(edges=EDGES):
    for seq in permutations(GOAL):
        start = "".join(seq)
        try:
            chip_plan(start, edges=edges)
        except ValueError:
            continue
        for method in ("random", "greedy", "memory", "bfs"):
            yield (start, method, *run(start, method, edges=edges))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("--crossed", action="store_true")
    args = parser.parse_args()
    edges = CROSSED if args.crossed else EDGES
    rows = list(compare(edges))
    with open(args.output, "w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("board", "method", "solved", "moves", "revisits"))
        writer.writerows(rows)
    for name in ("random", "greedy", "memory", "bfs"):
        part = [r for r in rows if r[1] == name]
        print(name, sum(r[2] for r in part), mean(r[3] for r in part),
              mean(r[4] for r in part), run(".OGBPY" if args.crossed else "P.OYGB", name, edges=edges))
