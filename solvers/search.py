"""Breadth-first traversal for unit-cost problems. Successor order breaks ties."""
from collections import deque, Counter
from time import perf_counter
from evaluation import metrics


def breadth_first(start, expand, goal=None):
    """Yield (state, depth, path). Build paths only for a requested goal."""
    if not metrics.current():
        for row in _walk(start, expand, goal):
            if goal is None or row[2] is not None:
                yield row
        return
    counts = Counter()
    t0 = perf_counter()
    stats = Counter(generated=1, max_frontier=1)
    for state, depth, path in _walk(start, expand, goal, stats):
        counts[depth] += 1
        if path is not None:
            _record(counts, depth, t0, stats)
            yield state, depth, path
            return
        if goal is None:
            yield state, depth, path
    _record(counts, None, t0, stats)


def _record(counts, solution, start, stats):
    run = metrics.current()
    number = len(run.tables["BFS"]) + 1
    run.add("BFS", generated=stats["generated"], expanded=stats["expanded"],
            revisited=stats["revisited"], pruned=stats["revisited"],
            max_frontier=stats["max_frontier"], search=number, visited=sum(counts.values()), layers=len(counts),
            max_depth=max(counts, default=None), widest=max(counts.values(), default=0),
            solution_depth=solution, elapsed_ms=metrics.ms(start))
    for depth, count in sorted(counts.items()):
        run.add("Layers", search=number, depth=depth, states=count)


def _walk(start, expand, goal, stats=None):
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
        yield state, depth, None
        if stats is not None:
            stats["expanded"] += 1
        for action, neighbor in expand(state):
            if stats is not None:
                stats["generated"] += 1
                stats["revisited"] += int(neighbor in parents)
            if neighbor not in parents:
                parents[neighbor] = (state, action) if goal is not None else None
                queue.append((neighbor, depth + 1))
                if stats is not None:
                    stats["max_frontier"] = max(stats["max_frontier"], len(queue))


def shortest_path(start, expand, goal):
    return next((path for _, _, path in breadth_first(start, expand, goal)), None)
