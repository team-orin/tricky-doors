"""
Mini-oyun ekranı -> soyut bulmaca dönüşümü (parser'lar).
Her mini-oyun tipi için: (1) tahta alanını bul, (2) hücrelere böl, (3) hücre içeriğini sınıflandır,
(4) çözücünün çıktısını ekran koordinatlarına çevir (cell_center).

Pratik yaklaşım (bu projede yeterli ve güvenilir):
  - Tahta dikdörtgenini bir kez elle işaretleyip data/episodes/epN.json'a yazın
    (tools/calibrate.py ile tıklayarak), ya da detect_board() ile otomatik bulun.
  - Hücre sınıflandırma: template matching (hücre tipleri bir kez kırpılıp data/templates/'a koyulur)
    veya basit özellikler (parlaklık = açık/kapalı; kenar yönleri = boru tipi).
  - Kaydırmalı resim bulmacasında parçaların hedef konumunu bulmak için komşu-kenar eşleştirme
    (sliding_image_order) kullanılır: çözülmüş resmi bilmeden sıralamayı çıkarır.
"""
from __future__ import annotations
from typing import List, Tuple, Dict, Optional
import numpy as np
import cv2

Box = Tuple[int, int, int, int]


def detect_board(img: np.ndarray, min_area_frac: float = 0.08) -> Optional[Box]:
    """Ekrandaki en büyük 'kare/dikdörtgen çerçeve'yi bulur (çoğu mini-oyun ortada çerçevelidir)."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    e = cv2.Canny(g, 50, 150)
    e = cv2.morphologyEx(e, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))  # hücreleri tek tahtaya birleştir
    cnts, _ = cv2.findContours(e, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    H, W = g.shape
    best, best_a = None, 0
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        a = w * h
        if a > best_a and a > min_area_frac * H * W and 0.5 < w / h < 2.0 and a < 0.9 * H * W:
            best, best_a = (x, y, w, h), a
    return best


def split_cells(img: np.ndarray, board: Box, rows: int, cols: int, pad: int = 4) -> List[List[np.ndarray]]:
    x, y, w, h = board
    cw, ch = w / cols, h / rows
    return [[img[int(y + r * ch) + pad:int(y + (r + 1) * ch) - pad, int(x + c * cw) + pad:int(x + (c + 1) * cw) - pad]
             for c in range(cols)] for r in range(rows)]


def cell_center(board: Box, rows: int, cols: int, r: int, c: int) -> Tuple[int, int]:
    x, y, w, h = board
    return int(x + (c + 0.5) * w / cols), int(y + (r + 0.5) * h / rows)


def classify_by_templates(cell: np.ndarray, templates: Dict[str, np.ndarray]) -> str:
    """Hücreyi şablonlardan en benzerine atar (TM_CCOEFF_NORMED, hücre boyutuna yeniden ölçekli)."""
    best, best_s = None, -2
    g = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
    for name, t in templates.items():
        tg = cv2.resize(cv2.cvtColor(t, cv2.COLOR_BGR2GRAY), (g.shape[1], g.shape[0]))
        s = cv2.matchTemplate(g, tg, cv2.TM_CCOEFF_NORMED)[0][0]
        if s > best_s:
            best, best_s = name, s
    return best


# ---------------- Lights-out: parlaklığa göre açık/kapalı ----------------
def parse_lights(img: np.ndarray, board: Box, rows: int, cols: int) -> List[List[int]]:
    cells = split_cells(img, board, rows, cols)
    vals = [[float(cv2.cvtColor(c, cv2.COLOR_BGR2HSV)[:, :, 2].mean()) for c in row] for row in cells]
    thr = (max(map(max, vals)) + min(map(min, vals))) / 2
    return [[1 if v > thr else 0 for v in row] for row in vals]


# ---------------- Boru: hücre kenarlarındaki 'açık uç' tespiti ----------------
def parse_pipes(img: np.ndarray, board: Box, rows: int, cols: int) -> Tuple[List[str], List[List[int]]]:
    """
    Her hücrenin 4 kenar orta noktasında boru rengi var mı diye bakar -> uç maskesi.
    Maskeyi (tip, mevcut_dönüş) çiftine çevirir. Boru rengi: hücre merkezinin baskın rengi.
    """
    from solvers.pipes import BASE_SHAPES, rotate, N, E, S, W
    cells = split_cells(img, board, rows, cols, pad=0)
    grid, rot = [], []
    for r in range(rows):
        row_t, row_r = '', []
        for c in range(cols):
            cell = cells[r][c]
            h, w = cell.shape[:2]
            center = cell[h // 2 - 3:h // 2 + 3, w // 2 - 3:w // 2 + 3].reshape(-1, 3).mean(0)
            def is_pipe(patch):
                return np.linalg.norm(patch.reshape(-1, 3).mean(0) - center) < 45
            mask = 0
            if is_pipe(cell[0:4, w // 2 - 3:w // 2 + 3]): mask |= N
            if is_pipe(cell[h // 2 - 3:h // 2 + 3, w - 4:w]): mask |= E
            if is_pipe(cell[h - 4:h, w // 2 - 3:w // 2 + 3]): mask |= S
            if is_pipe(cell[h // 2 - 3:h // 2 + 3, 0:4]): mask |= W
            # maskeyi (tip, dönüş)'e çevir
            found = ('.', 0)
            for t, base in BASE_SHAPES.items():
                for k in range(4):
                    if rotate(base, k) == mask:
                        found = (t, k); break
                if found[0] != '.' or mask == 0:
                    break
            row_t += found[0]; row_r.append(found[1])
        grid.append(row_t); rot.append(row_r)
    return grid, rot


# ---------------- Kaydırmalı resim: parçaların doğru sırasını kenar uyumundan çıkar ----------------
def sliding_image_order(cells: List[List[np.ndarray]], empty_rc: Tuple[int, int]) -> List[List[int]]:
    """
    Resim parçalarının hedef konumunu, parça kenarlarının birbirine ne kadar iyi uyduğundan çıkarır.
    3x3 tahtalarda tüm 8! permütasyon üzerinden Exact Branch-and-Bound (+ çözülebilirlik paritesi)
    ile global optimumu bulur; daha büyük tahtalarda greedy çoklu-başlangıç kullanır.
    """
    R, C = len(cells), len(cells[0])
    pieces = {(r, c): cells[r][c] for r in range(R) for c in range(C) if (r, c) != empty_rc}
    pos_list = sorted(pieces.keys())
    k_n = len(pos_list)

    def edge(img, side):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
        if side == 'T': return g[:2].mean(axis=0)
        if side == 'B': return g[-2:].mean(axis=0)
        if side == 'L': return g[:, :2].mean(axis=1)
        return g[:, -2:].mean(axis=1)

    edges = {
        idx: {s: edge(pieces[pos_list[idx]], s) for s in ('T', 'B', 'L', 'R')}
        for idx in range(k_n)
    }
    rcost = [[0.0] * k_n for _ in range(k_n)]
    bcost = [[0.0] * k_n for _ in range(k_n)]
    for i in range(k_n):
        for j in range(k_n):
            if i == j:
                continue
            ea, eb = edges[i]['R'], edges[j]['L']
            m = min(len(ea), len(eb))
            rcost[i][j] = float(np.abs(ea[:m] - eb[:m]).mean())
            ea2, eb2 = edges[i]['B'], edges[j]['T']
            m2 = min(len(ea2), len(eb2))
            bcost[i][j] = float(np.abs(ea2[:m2] - eb2[:m2]).mean())

    goal_cells = [(r, c) for r in range(R) for c in range(C)]
    goal_cells.remove((R - 1, C - 1))  # boşluk sağ-altta olsun (çoğu bulmaca)

    # Exact Branch-and-Bound for 3x3 (8! = 40,320 -> <15ms, globally optimal & solvable!)
    if R == 3 and C == 3 and k_n == 8:
        from solvers.sliding import SlidingPuzzle
        sp = SlidingPuzzle(3, 3)
        best_cost = [1e18]
        best_assign: List[Optional[List[int]]] = [None]
        assign = [-1] * 8
        used = [False] * 8

        def dfs(step: int, acc: float) -> None:
            if acc >= best_cost[0]:
                return
            if step == 8:
                # Verify sliding solvability parity before accepting!
                num_of = {pos_list[assign[g]]: g + 1 for g in range(8)}
                flat = tuple(0 if (r, c) == empty_rc else num_of[(r, c)] for r in range(3) for c in range(3))
                if sp.is_solvable(flat):
                    best_cost[0] = acc
                    best_assign[0] = list(assign)
                return
            gr, gc = goal_cells[step]
            left_i = assign[gr * 3 + (gc - 1)] if gc > 0 else -1
            up_i = assign[(gr - 1) * 3 + gc] if gr > 0 else -1
            cands = []
            for p in range(8):
                if used[p]:
                    continue
                d = (rcost[left_i][p] if left_i >= 0 else 0.0) + (bcost[up_i][p] if up_i >= 0 else 0.0)
                if acc + d < best_cost[0]:
                    cands.append((d, p))
            cands.sort()
            for d, p in cands:
                used[p] = True
                assign[step] = p
                dfs(step + 1, acc + d)
                used[p] = False

        dfs(0, 0.0)
        if best_assign[0] is not None:
            number_of_piece = {pos_list[best_assign[0][g]]: g + 1 for g in range(8)}
            board = [[0] * C for _ in range(R)]
            for pos in pieces:
                board[pos[0]][pos[1]] = number_of_piece[pos]
            return board

    # Fallback multi-start greedy for larger boards (e.g. 4x4).
    best_total, best_map = 1e18, None
    for start in range(k_n):
        placed = {(0, 0): start}
        rem = set(range(k_n)) - {start}
        total = 0.0
        for (r, c) in goal_cells[1:]:
            cands = []
            for p in rem:
                s = 0.0
                if c > 0: s += rcost[placed[(r, c - 1)]][p]
                if r > 0: s += bcost[placed[(r - 1, c)]][p]
                cands.append((s, p))
            s, p = min(cands)
            placed[(r, c)] = p
            rem.remove(p)
            total += s
        if total < best_total:
            best_total, best_map = total, dict(placed)
    number_of_piece = {pos_list[idx]: gr * C + gc + 1 for (gr, gc), idx in best_map.items()}
    board = [[0] * C for _ in range(R)]
    for (r, c) in pieces:
        board[r][c] = number_of_piece[(r, c)]
    return board


def match_to_preview(cells: List[List[np.ndarray]], preview: np.ndarray, empty_rc: Tuple[int, int]) -> List[List[int]]:
    """Ön izleme resmi varsa: her parça ön izlemenin hangi hücresine benziyor -> güvenilir sıralama."""
    R, C = len(cells), len(cells[0])
    ph, pw = preview.shape[:2]
    pcells = [[cv2.resize(preview[int(r * ph / R):int((r + 1) * ph / R), int(c * pw / C):int((c + 1) * pw / C)],
                          (cells[0][0].shape[1], cells[0][0].shape[0])) for c in range(C)] for r in range(R)]
    board = [[0] * C for _ in range(R)]
    for r in range(R):
        for c in range(C):
            if (r, c) == empty_rc: continue
            g = cv2.cvtColor(cells[r][c], cv2.COLOR_BGR2GRAY)
            best, bs = None, -2
            for gr in range(R):
                for gc in range(C):
                    pg = cv2.cvtColor(pcells[gr][gc], cv2.COLOR_BGR2GRAY)
                    s = cv2.matchTemplate(g, pg, cv2.TM_CCOEFF_NORMED)[0][0]
                    if s > bs: best, bs = (gr, gc), s
            board[r][c] = best[0] * C + best[1] + 1
    return board
