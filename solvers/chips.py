"""Exact distance oracle for the six-slot puzzle."""
from solvers.search import breadth_first
from functools import lru_cache
from evaluation import metrics
from time import perf_counter

GOAL = "GBY.OP"
EDGES = ((1, 2, 3), (0, 2, 4), (0, 1), (0, 5), (1, 5), (3, 4))


CROSSED = ((1, 2, 3), (0, 4, 5), (0, 4), (0, 4, 5), (1, 2, 3), (1, 3))


def move(state, slot, edges=EDGES):
    hole = state.index(".")
    if slot not in edges[hole]:
        raise ValueError("Slot is not adjacent to the empty space")
    cells = list(state)
    cells[hole], cells[slot] = cells[slot], "."
    return "".join(cells)


@lru_cache(maxsize=4)
def _distances(target, edges):
    # Swaps are reversible, so a single BFS covers every possible start.
    def expand(state):
        for slot in edges[state.index(".")]:
            yield slot, move(state, slot, edges)

    return {state: depth for state, depth, _ in breadth_first(target, expand)}


def chip_plan(start, target=GOAL, edges=EDGES):
    if sorted(start) != sorted(GOAL) or sorted(target) != sorted(GOAL):
        raise ValueError("Expected each chip and the empty slot exactly once")
    t0 = perf_counter()
    hits = _distances.cache_info().hits
    distance = _distances(target, edges)
    initial = start
    if start not in distance:
        raise ValueError("Target is unreachable on this board")
    path = []
    while start != target:
        # Preserve the original forward BFS tie-break for recorded actions.
        for slot in edges[start.index(".")]:
            neighbor = move(start, slot, edges)
            if distance[neighbor] == distance[start] - 1:
                path.append(slot)
                start = neighbor
                break
    metrics.emit("Chips", board=initial, target=target, solution_depth=len(path),
                 reachable=len(distance), cache_hit=_distances.cache_info().hits>hits,
                 elapsed_ms=metrics.ms(t0))
    return path
