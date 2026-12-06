def solve(fixed, occupied):
    """Columns and rows are numbered 1..8. Return target rows."""
    def visit(rows):
        c = len(rows) + 1
        if c == 9:
            yield rows
            return
        for r in range(1, 9):
            if c in fixed and fixed[c] != r:
                continue
            if all(r != s and abs(r-s) != c-j
                   for j, s in enumerate(rows, 1)):
                yield from visit(rows + (r,))
    return max(visit(()), default=None,
               key=lambda p: len(set(enumerate(p, 1)) & occupied))
