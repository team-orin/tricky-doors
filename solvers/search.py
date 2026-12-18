"""Breadth-first traversal for unit-cost problems. Successor order breaks ties."""
from collections import deque


def breadth_first(start, expand, goal=None):
    """Yield (state, depth, path). Build paths only for a requested goal."""
    queue = deque([(start, 0)])
    parents = {start: None}
    while queue:
        state, depth = queue.popleft()
        if goal is not None and goal(state):
            path = []
            cursor = state
            while parents[cursor] is not None:
                cursor, action = parents[cursor]
                path.append(action)
            yield state, depth, path[::-1]
            return
        if goal is None:
            yield state, depth, None
        for action, neighbor in expand(state):
            if neighbor not in parents:
                parents[neighbor] = (state, action) if goal is not None else None
                queue.append((neighbor, depth + 1))


def shortest_path(start, expand, goal):
    return next((path for _, _, path in breadth_first(start, expand, goal)), None)
