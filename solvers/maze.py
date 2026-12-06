"""
Labirent / top yuvarlama / kaydırma (ice-sliding) bulmacaları.
Yöntem: BFS (en kısa yol). İki mod:
  - 'step'  : her hamle bir hücre (klasik labirent)
  - 'slide' : her hamle duvara çarpana kadar kayar (buz labirenti, Tricky Doors'ta sık görülür)
Girdi: ['#####', '#S..#', '#.#G#', ...]  (#: duvar, S: başlangıç, G: hedef)
Çıktı: yön listesi ['U','R','D',...] -> oyunda ok/kaydırma olarak uygulanır.
"""
from collections import deque
from typing import List, Optional, Tuple

MOVES = {'U': (-1, 0), 'D': (1, 0), 'L': (0, -1), 'R': (0, 1)}


def _find(grid, ch):
    for r, row in enumerate(grid):
        c = row.find(ch)
        if c >= 0:
            return r, c
    raise ValueError(f"'{ch}' bulunamadı")


def solve(grid: List[str], mode: str = 'step') -> Optional[List[str]]:
    R, C = len(grid), len(grid[0])
    start, goal = _find(grid, 'S'), _find(grid, 'G')
    free = lambda r, c: 0 <= r < R and 0 <= c < C and grid[r][c] != '#'

    def step(pos, d):
        dr, dc = MOVES[d]
        r, c = pos
        if mode == 'step':
            return (r + dr, c + dc) if free(r + dr, c + dc) else None
        # slide
        while free(r + dr, c + dc):
            r, c = r + dr, c + dc
            if (r, c) == goal:
                break
        return (r, c) if (r, c) != pos else None

    q = deque([start]); parent = {start: (None, None)}
    while q:
        p = q.popleft()
        if p == goal:
            path = []
            while parent[p][0] is not None:
                p, d = parent[p]; path.append(d)
            return path[::-1]
        for d in MOVES:
            np_ = step(p, d)
            if np_ and np_ not in parent:
                parent[np_] = (p, d); q.append(np_)
    return None
