from time import perf_counter
from evaluation import metrics


def solve(fixed, occupied):
    """Columns and rows are numbered 1..8. Return target rows."""
    start = perf_counter()
    nodes = attempts = rejected = solutions = dead_ends = max_depth = 0

    def visit(rows):
        nonlocal nodes, attempts, rejected, solutions, dead_ends, max_depth
        nodes += 1
        max_depth = max(max_depth, len(rows))
        c = len(rows) + 1
        if c == 9:
            solutions += 1
            yield rows
            return
        children = 0
        for r in range(1, 9):
            if c in fixed and fixed[c] != r:
                continue
            attempts += 1
            if all(r != s and abs(r-s) != c-j
                   for j, s in enumerate(rows, 1)):
                children += 1
                yield from visit(rows + (r,))
            else:
                rejected += 1
        if not children:
            dead_ends += 1

    answer = max(visit(()), default=None,
                 key=lambda p: len(set(enumerate(p, 1)) & occupied))
    metrics.emit("Queens", generated=attempts+1, expanded=nodes-solutions, pruned=rejected,
                 backtracks=nodes-1, max_frontier=max_depth+1, fixed=len(fixed), nodes=nodes, candidate_checks=attempts,
                 rejected=rejected, dead_ends=dead_ends, solutions=solutions,
                 max_depth=max_depth, elapsed_ms=metrics.ms(start))
    return answer
