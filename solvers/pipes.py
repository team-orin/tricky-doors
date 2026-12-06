"""
Boru döndürme bulmacası (Pipes / Plumber) çözücü.
Yöntem: CSP + backtracking + forward checking (ders konusu).

Her hücre bir boru parçası; 90° adımlarla döndürülebilir. Kısıt: her bağlantı ucu
komşunun ona bakan ucuyla eşleşmeli; tahta kenarına açık uç kalamaz (kaynak/hedef hariç).

Boru tipleri (uç setleri, yön kodları: N=1, E=2, S=4, W=8):
  'I' düz        {N,S}
  'L' dirsek     {N,E}
  'T' üçlü       {N,E,W}
  '+' dörtlü     {N,E,S,W}
  '.' boş        {}
  'o' tek uçlu   {N}   (kaynak/musluk gibi)
Çıktı: her hücre için saat yönünde kaç kez tıklanacağı (0..3).
"""
from __future__ import annotations
from typing import List, Dict, Tuple, Optional, Set

N, E, S, W = 1, 2, 4, 8
OPP = {N: S, S: N, E: W, W: E}
DIRS = {N: (-1, 0), E: (0, 1), S: (1, 0), W: (0, -1)}

BASE_SHAPES: Dict[str, int] = {
    'I': N | S,
    'L': N | E,
    'T': N | E | W,
    '+': N | E | S | W,
    '.': 0,
    'o': N,
}


def rotate(mask: int, k: int) -> int:
    """mask'ı k kez 90° saat yönünde döndür (N->E->S->W->N)."""
    for _ in range(k % 4):
        m = 0
        if mask & N: m |= E
        if mask & E: m |= S
        if mask & S: m |= W
        if mask & W: m |= N
        mask = m
    return mask


def orientations(shape: str) -> List[Tuple[int, int]]:
    """(dönüş_sayısı, mask) listesi; aynı mask'ı veren dönüşler elenir."""
    seen: Set[int] = set()
    out = []
    for k in range(4):
        m = rotate(BASE_SHAPES[shape], k)
        if m not in seen:
            seen.add(m)
            out.append((k, m))
    return out


class PipeCSP:
    def __init__(self, grid: List[str], current_rot: Optional[List[List[int]]] = None,
                 open_edges: Optional[Set[Tuple[int, int, int]]] = None):
        """
        grid        : ['LIL', 'T+T', ...] tip harfleri
        current_rot : parçaların şu anki dönüşü (0..3), baz şekle göre. None -> 0.
        open_edges  : tahta kenarında açık olmasına izin verilen (r,c,dir) uçları
                      (ör. soldaki musluk girişi, sağdaki çıkış).
        """
        self.grid = grid
        self.R, self.C = len(grid), len(grid[0])
        self.cur = current_rot or [[0] * self.C for _ in range(self.R)]
        self.open_edges = open_edges or set()
        self.domains = {(r, c): orientations(grid[r][c]) for r in range(self.R) for c in range(self.C)}

    def _consistent(self, assign: Dict[Tuple[int, int], int], r: int, c: int, mask: int) -> bool:
        for d, (dr, dc) in DIRS.items():
            nr, nc = r + dr, c + dc
            has = bool(mask & d)
            if not (0 <= nr < self.R and 0 <= nc < self.C):
                if has and (r, c, d) not in self.open_edges:
                    return False
                continue
            if (nr, nc) in assign:
                nhas = bool(assign[(nr, nc)] & OPP[d])
                if has != nhas:
                    return False
        return True

    def solve(self) -> Optional[List[List[int]]]:
        cells = sorted(self.domains, key=lambda p: len(self.domains[p]))  # MRV
        assign: Dict[Tuple[int, int], int] = {}
        chosen: Dict[Tuple[int, int], int] = {}

        def bt(i: int) -> bool:
            if i == len(cells):
                return True
            r, c = cells[i]
            for k, m in self.domains[(r, c)]:
                if self._consistent(assign, r, c, m):
                    assign[(r, c)] = m
                    chosen[(r, c)] = k
                    if bt(i + 1):
                        return True
                    del assign[(r, c)]
                    del chosen[(r, c)]
            return False

        if not bt(0):
            return None
        # hedef dönüş - şu anki dönüş = tıklama sayısı (saat yönü)
        clicks = [[(chosen[(r, c)] - self.cur[r][c]) % 4 for c in range(self.C)] for r in range(self.R)]
        return clicks


def solve(grid: List[str], current_rot=None, open_edges=None) -> Optional[List[List[int]]]:
    return PipeCSP(grid, current_rot, open_edges).solve()
