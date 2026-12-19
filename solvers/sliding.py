"""
Kaydırmalı bulmaca (8-puzzle, 15-puzzle, NxM) çözücü.
Yöntem: A* (Manhattan + Linear Conflict heuristic), büyük tahtalar için IDA*.

Girdi : 2D liste. 0 = boş hücre. Hedef varsayılan olarak 1..N-1 sıralı, 0 sonda.
Çıktı : boş hücreye komşu olan ve kaydırılacak hücrelerin koordinat listesi
        -> oyunda tam olarak bu hücrelere sırayla tıklanır.
"""
from __future__ import annotations
import heapq
from time import perf_counter
from evaluation import metrics
from typing import List, Tuple, Optional

Board = Tuple[int, ...]
Pos = Tuple[int, int]


class SlidingPuzzle:
    def __init__(self, rows: int, cols: int, goal: Optional[List[List[int]]] = None):
        self.rows, self.cols = rows, cols
        n = rows * cols
        if goal is None:
            goal_flat = tuple(list(range(1, n)) + [0])
        else:
            goal_flat = tuple(v for row in goal for v in row)
        self.goal = goal_flat
        # her değerin hedef konumu (heuristic için)
        self.goal_pos = {v: divmod(i, cols) for i, v in enumerate(goal_flat)}

    # ---------- yardımcılar ----------
    def _h(self, b: Board) -> int:
        """Manhattan + linear conflict (kabul edilebilir heuristic)."""
        dist = 0
        for i, v in enumerate(b):
            if v == 0:
                continue
            r, c = divmod(i, self.cols)
            gr, gc = self.goal_pos[v]
            dist += abs(r - gr) + abs(c - gc)
        # linear conflict: aynı satır/sütunda hedefi aynı hatta olan ters sıralı çiftler
        conflicts = 0
        for r in range(self.rows):
            row = [b[r * self.cols + c] for c in range(self.cols)]
            tiles = [(c, v) for c, v in enumerate(row) if v and self.goal_pos[v][0] == r]
            for i in range(len(tiles)):
                for j in range(i + 1, len(tiles)):
                    if self.goal_pos[tiles[i][1]][1] > self.goal_pos[tiles[j][1]][1]:
                        conflicts += 1
        for c in range(self.cols):
            col = [b[r * self.cols + c] for r in range(self.rows)]
            tiles = [(r, v) for r, v in enumerate(col) if v and self.goal_pos[v][1] == c]
            for i in range(len(tiles)):
                for j in range(i + 1, len(tiles)):
                    if self.goal_pos[tiles[i][1]][0] > self.goal_pos[tiles[j][1]][0]:
                        conflicts += 1
        return dist + 2 * conflicts

    def _neighbors(self, b: Board):
        z = b.index(0)
        zr, zc = divmod(z, self.cols)
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = zr + dr, zc + dc
            if 0 <= nr < self.rows and 0 <= nc < self.cols:
                ni = nr * self.cols + nc
                nb = list(b)
                nb[z], nb[ni] = nb[ni], nb[z]
                yield tuple(nb), (nr, nc)  # (yeni tahta, tıklanan hücre)

    def is_solvable(self, b: Board) -> bool:
        tiles = [v for v in b if v]
        inv = sum(1 for i in range(len(tiles)) for j in range(i + 1, len(tiles)) if tiles[i] > tiles[j])
        if self.cols % 2 == 1:
            return inv % 2 == 0
        zrow_from_bottom = self.rows - (b.index(0) // self.cols)
        return (inv + zrow_from_bottom) % 2 == 1

    # ---------- A* ----------
    def solve_astar(self, start: List[List[int]], max_nodes: int = 2_000_000) -> Optional[List[Pos]]:
        s = tuple(v for row in start for v in row)
        if not self.is_solvable(s):
            return None
        start_time = perf_counter()
        generated, pruned, revisited, peak, depth = 1, 0, 0, 1, 0
        def finish(path):
            metrics.emit("Sliding", algorithm="A*", expanded=expanded, generated=generated,
                         pruned=pruned, revisited=revisited, max_frontier=peak, max_depth=depth,
                         elapsed_ms=metrics.ms(start_time), solution_depth=len(path) if path is not None else None)
            return path
        open_heap = [(self._h(s), 0, s)]
        parent = {s: (None, None)}
        g_best = {s: 0}
        expanded = 0
        while open_heap:
            f, g, b = heapq.heappop(open_heap)
            if b == self.goal:
                return finish(self._reconstruct(parent, b))
            if g > g_best.get(b, 1 << 30):
                continue
            if expanded >= max_nodes:
                return finish(None)
            expanded += 1
            for nb, click in self._neighbors(b):
                generated += 1
                depth = max(depth, g+1)
                revisited += int(nb in g_best)
                ng = g + 1
                if ng < g_best.get(nb, 1 << 30):
                    g_best[nb] = ng
                    parent[nb] = (b, click)
                    heapq.heappush(open_heap, (ng + self._h(nb), ng, nb))
                    peak = max(peak, len(open_heap))
                else:
                    pruned += 1
        return finish(None)

    # ---------- IDA* (15-puzzle ve üstü için bellek dostu) ----------
    def solve_idastar(self, start: List[List[int]]) -> Optional[List[Pos]]:
        s = tuple(v for row in start for v in row)
        if not self.is_solvable(s):
            return None
        start_time = perf_counter()
        generated = expanded = pruned = revisited = depth = backtracks = 0
        def finish(path):
            metrics.emit("Sliding", algorithm="IDA*", expanded=expanded, generated=generated,
                         pruned=pruned, revisited=revisited, backtracks=backtracks,
                         max_frontier=depth+1, max_depth=depth, elapsed_ms=metrics.ms(start_time),
                         solution_depth=len(path) if path is not None else None)
            return path
        bound = self._h(s)
        path: List[Pos] = []

        def search(b: Board, g: int, bound: int, prev: Optional[Board]):
            nonlocal generated, expanded, pruned, revisited, depth, backtracks
            depth = max(depth,g)
            f = g + self._h(b)
            if f > bound:
                pruned += 1
                return f, None
            if b == self.goal:
                return -1, list(path)
            expanded += 1
            mn = 1 << 30
            for nb, click in self._neighbors(b):
                generated += 1
                if nb == prev:
                    revisited += 1
                    pruned += 1
                    continue
                path.append(click)
                t, sol = search(nb, g + 1, bound, b)
                if sol is not None:
                    return -1, sol
                path.pop()
                backtracks += 1
                mn = min(mn, t)
            return mn, None

        while True:
            generated += 1
            t, sol = search(s, 0, bound, None)
            if sol is not None:
                return finish(sol)
            if t >= 1 << 30:
                return finish(None)
            bound = t

    def solve(self, start: List[List[int]]) -> Optional[List[Pos]]:
        if self.rows * self.cols <= 9:
            return self.solve_astar(start)
        return self.solve_idastar(start)

    @staticmethod
    def _reconstruct(parent, b) -> List[Pos]:
        clicks = []
        while parent[b][0] is not None:
            b, click = parent[b]
            clicks.append(click)
        return clicks[::-1]


def solve(board: List[List[int]], goal: Optional[List[List[int]]] = None) -> Optional[List[Pos]]:
    """Kolay kullanım: solve([[1,2,3],[4,0,6],[7,5,8]]) -> [(2,1),(2,2)] gibi."""
    return SlidingPuzzle(len(board), len(board[0]), goal).solve(board)
