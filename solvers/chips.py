"""Exact distance oracle for the six-slot puzzle."""
from collections import deque
from functools import lru_cache

GOAL = "GBY.OP"
EDGES = ((1, 2, 3), (0, 2, 4), (0, 1), (0, 5), (1, 5), (3, 4))


def move(state, slot):
    hole = state.index(".")
    if slot not in EDGES[hole]:
        raise ValueError("Slot is not adjacent to the empty space")
    cells = list(state)
    cells[hole], cells[slot] = cells[slot], "."
    return "".join(cells)


@lru_cache(maxsize=4)
def _distances(target):
    # Swaps are reversible, so a single BFS covers every possible start.
    distance = {target: 0}
    queue = deque([target])
    while queue:
        state = queue.popleft()
        for slot in EDGES[state.index(".")]:
            neighbor = move(state, slot)
            if neighbor not in distance:
                distance[neighbor] = distance[state] + 1
                queue.append(neighbor)
    return distance


def chip_plan(start, target=GOAL):
    if sorted(start) != sorted(GOAL) or sorted(target) != sorted(GOAL):
        raise ValueError("Expected each chip and the empty slot exactly once")
    distance = _distances(target)
    path = []
    while start != target:
        # Preserve the original forward BFS tie-break for recorded actions.
        for slot in EDGES[start.index(".")]:
            neighbor = move(start, slot)
            if distance[neighbor] == distance[start] - 1:
                path.append(slot)
                start = neighbor
                break
    return path
