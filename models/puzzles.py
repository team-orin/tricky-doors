"""Multi-puzzle vision and exact-solver policy for `main.py live`.

Supports:
  1. Automatic 8x8 Eight-Queens board detection + online fixed-piece discovery
     via two-turn (select source -> tap destination) moves using `solvers.queens`.
  2. Calibrated episode puzzles (`data/episodes/epNN.json` + templates in
     `data/templates/minigames/`) for `pipes`, `sliding`, `lights`, and `queens`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import cv2
import numpy as np

from bridge.schema import reserved
from perception import minigame_parsers as MP
from perception.screen import scene_distance
from solvers import lights_out, pipes, queens, sliding

Box = Tuple[int, int, int, int]
QueenPos = Tuple[int, int]  # (col, row), 1-indexed as required by solvers.queens

_ROOT = Path(__file__).resolve().parent.parent
_EPISODE_CACHE: Dict[int, Dict[str, dict]] = {}
_TEMPLATE_CACHE: Optional[Dict[str, np.ndarray]] = None

_STATE: Dict[str, object] = {
    "session": None,
    "queens_fixed": {},        # col -> row (1-indexed)
    "queens_pending": None,    # (board, src_cr, dst_cr)
    "queens_verify": None,     # (board, src_cr, dst_cr)
    "queens_wait_done": False,
    "sliding_plan": None,      # (puzzle_name, [(r, c), ...])
    "stalls": {},
    "blacklisted": set(),
}


def _sync_session(obs: dict) -> None:
    obs_id = obs.get("id", "")
    session = obs_id.split("/")[0] if "/" in obs_id else obs_id
    if _STATE["session"] != session:
        _STATE["session"] = session
        _STATE["queens_fixed"] = {}
        _STATE["queens_pending"] = None
        _STATE["queens_verify"] = None
        _STATE["queens_wait_done"] = False
        _STATE["sliding_plan"] = None
        _STATE["stalls"] = {}
        _STATE["blacklisted"] = set()


def _safe_tap(obs: dict, bgr: np.ndarray, xy: Tuple[int, int]) -> Optional[dict]:
    size = obs.get("size") or [int(bgr.shape[1]), int(bgr.shape[0])]
    x, y = int(xy[0]), int(xy[1])
    if not (0 <= x < size[0] and 0 <= y < size[1]) or reserved(x, y, size):
        return None
    return {"id": obs["id"], "op": "tap", "xy": [x, y]}


def _decode_scene(obs: dict) -> Optional[List[int]]:
    sc = obs.get("scene")
    if not isinstance(sc, list) or not sc:
        return None
    try:
        return [int(v, 16) if isinstance(v, str) else int(v) for v in sc]
    except ValueError:
        return None


def _scene_key(obs: dict) -> Tuple[str, ...]:
    sc = obs.get("scene")
    return tuple(sc[:32]) if isinstance(sc, list) else ()


def _load_templates() -> Dict[str, np.ndarray]:
    global _TEMPLATE_CACHE
    if _TEMPLATE_CACHE is not None:
        return _TEMPLATE_CACHE
    tpl_dir = _ROOT / "data" / "templates" / "minigames"
    loaded: Dict[str, np.ndarray] = {}
    if tpl_dir.is_dir():
        for p in sorted(tpl_dir.glob("*.png")):
            img = cv2.imread(str(p))
            if img is not None:
                loaded[p.stem] = img
    _TEMPLATE_CACHE = loaded
    return loaded


def _load_episode_minigames(episode: Optional[int]) -> Dict[str, dict]:
    if episode is None:
        return {}
    if episode in _EPISODE_CACHE:
        return _EPISODE_CACHE[episode]
    path = _ROOT / "data" / "episodes" / f"ep{int(episode):02d}.json"
    if not path.is_file():
        _EPISODE_CACHE[episode] = {}
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        mgs = data.get("minigames", {}) if isinstance(data, dict) else {}
    except Exception:
        mgs = {}
    _EPISODE_CACHE[episode] = mgs
    return mgs


# ---------------- Automatic 8x8 Queens board detection & parsing ----------------

def _checkerboard_score(bgr: np.ndarray, board: Box) -> float:
    """Measure how closely `board` matches an alternating 8x8 light/dark checkerboard."""
    x, y, bw, bh = board
    if bw < 160 or bh < 160 or not (0.82 <= bw / max(bh, 1) <= 1.22):
        return 0.0
    cells = MP.split_cells(bgr, board, 8, 8, pad=max(1, int(min(bw, bh) / 8 * 0.08)))
    if any(c.size == 0 for row in cells for c in row):
        return 0.0

    # Sample cell border strips (less occluded by pieces sitting in the center).
    bg_luma = np.zeros((8, 8), dtype=np.float32)
    for r in range(8):
        for c in range(8):
            cell = cells[r][c]
            ch, cw = cell.shape[:2]
            gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY).astype(np.float32)
            strip = max(2, min(ch, cw) // 5)
            border = np.concatenate([
                gray[:strip, :].ravel(),
                gray[-strip:, :].ravel(),
                gray[:, :strip].ravel(),
                gray[:, -strip:].ravel(),
            ])
            bg_luma[r, c] = float(np.median(border))

    parity = np.array([[1.0 if (r + c) % 2 == 0 else -1.0 for c in range(8)] for r in range(8)], dtype=np.float32)
    even_vals = bg_luma[parity > 0]
    odd_vals = bg_luma[parity < 0]
    contrast = abs(float(np.median(even_vals) - np.median(odd_vals)))
    if contrast < 28.0:
        return 0.0

    centered = bg_luma - float(bg_luma.mean())
    denom = float(np.linalg.norm(centered) * np.linalg.norm(parity)) + 1e-6
    corr = abs(float(np.sum(centered * parity)) / denom)
    if corr < 0.65:
        return 0.0

    # Verify crisp 8x8 internal grid lines.
    roi_gray = cv2.cvtColor(bgr[y:y + bh, x:x + bw], cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = np.abs(cv2.Sobel(roi_gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(roi_gray, cv2.CV_32F, 0, 1, ksize=3))
    cw_f, ch_f = bw / 8.0, bh / 8.0
    band = max(1, int(min(cw_f, ch_f) * 0.1))
    v_seam = np.mean([gx[:, max(0, int(round(c * cw_f)) - band):min(bw, int(round(c * cw_f)) + band + 1)].mean() for c in range(1, 8)])
    h_seam = np.mean([gy[max(0, int(round(r * ch_f)) - band):min(bh, int(round(r * ch_f)) + band + 1), :].mean() for r in range(1, 8)])
    seam_ratio = min(float(v_seam) / (float(gx.mean()) + 1e-3), float(h_seam) / (float(gy.mean()) + 1e-3))
    if seam_ratio < 1.25:
        return 0.0
    return corr * (contrast / 255.0) * seam_ratio


def locate_queens(obs, bgr: np.ndarray) -> Optional[Box]:
    """Detect an 8x8 chessboard in `bgr` -> (x, y, w, h) or None."""
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3:
        return None
    h, w = bgr.shape[:2]
    if min(h, w) < 200:
        return None

    play_h = int(h * 0.88)
    roi = bgr[:play_h, :]
    boxes: List[Box] = []

    b0 = MP.detect_board(roi, min_area_frac=0.08)
    if b0 is not None:
        boxes.append(b0)

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    for lo, hi in ((40, 120), (80, 200)):
        edges = cv2.Canny(gray, lo, hi)
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((19, 19), np.uint8))
        cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            x, y, bw, bh = cv2.boundingRect(c)
            area = bw * bh
            if 0.08 * h * w <= area <= 0.78 * h * w and 0.80 <= bw / max(bh, 1) <= 1.25:
                boxes.append((int(x), int(y), int(bw), int(bh)))

    best_score, best_box = 0.25, None
    for box in boxes:
        sc = _checkerboard_score(bgr, box)
        if sc > best_score:
            best_score, best_box = sc, box
    return best_box


def parse_queens(bgr: np.ndarray, board: Box) -> Set[QueenPos]:
    """Read occupied (col, row) squares (1-indexed) on an 8x8 chessboard."""
    cells = MP.split_cells(bgr, board, 8, 8, pad=max(2, int(min(board[2], board[3]) / 8 * 0.1)))
    centers: Dict[Tuple[int, int], np.ndarray] = {}
    edge_scores = np.zeros((8, 8), dtype=np.float32)
    mean_colors = np.zeros((8, 8, 3), dtype=np.float32)

    for r in range(8):
        for c in range(8):
            cell = cells[r][c]
            ch, cw = cell.shape[:2]
            my, mx = max(1, ch // 5), max(1, cw // 5)
            core = cell[my:ch - my, mx:cw - mx]
            if core.size == 0:
                core = cell
            lab = cv2.cvtColor(core, cv2.COLOR_BGR2LAB).astype(np.float32)
            mean_colors[r, c] = lab.reshape(-1, 3).mean(axis=0)
            gray = cv2.cvtColor(core, cv2.COLOR_BGR2GRAY).astype(np.float32)
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            edge_scores[r, c] = float(np.hypot(gx, gy).mean())
            centers[(r, c)] = core

    # Self-calibrating empty-square prototype per square parity (at least 24/32 are empty).
    anomalies = np.zeros((8, 8), dtype=np.float32)
    for parity in (0, 1):
        coords = [(r, c) for r in range(8) for c in range(8) if (r + c) % 2 == parity]
        proto_color = np.median(np.array([mean_colors[r, c] for r, c in coords]), axis=0)
        proto_edge = float(np.median([edge_scores[r, c] for r, c in coords]))
        for r, c in coords:
            color_dev = float(np.linalg.norm(mean_colors[r, c] - proto_color))
            edge_dev = max(0.0, float(edge_scores[r, c] - proto_edge))
            anomalies[r, c] = color_dev + 0.6 * edge_dev

    flat = np.sort(anomalies.ravel())
    # Robust noise floor from the lower 75% (guaranteed empty squares).
    noise_med = float(np.median(flat[:48]))
    noise_mad = float(np.median(np.abs(flat[:48] - noise_med))) + 1.0
    thr = max(18.0, noise_med + 5.0 * noise_mad)

    occupied: Set[QueenPos] = set()
    ranked = sorted(
        ((float(anomalies[r, c]), c + 1, r + 1) for r in range(8) for c in range(8)),
        reverse=True,
    )
    above = [(sc, col, row) for sc, col, row in ranked if sc >= thr]
    if len(above) == 8:
        chosen = above
    elif 8 <= len(above) <= 12:
        chosen = above[:8]
    elif 1 <= len(above) < 8:
        chosen = above
    else:
        return set()

    for _, col, row in chosen:
        occupied.add((col, row))
    return occupied


def _decide_queens(obs: dict, bgr: np.ndarray, board: Box, fixed_cfg: Optional[Dict[int, int]] = None) -> Optional[dict]:
    prev = obs.get("previous")
    prev_was_us = isinstance(prev, dict) and str(prev.get("policy", "")).endswith("puzzles:decide")

    occupied = parse_queens(bgr, board)
    if len(occupied) != 8:
        _STATE["queens_pending"] = None
        _STATE["queens_verify"] = None
        return None

    fixed: Dict[int, int] = dict(_STATE["queens_fixed"])
    if fixed_cfg:
        for k, v in fixed_cfg.items():
            fixed[int(k)] = int(v)

    # Check if we just completed step 2 of a move; if source didn't vacate, mark it fixed.
    if _STATE["queens_verify"] is not None and prev_was_us:
        _, src_cr, dst_cr = _STATE["queens_verify"]
        _STATE["queens_verify"] = None
        if src_cr in occupied and dst_cr not in occupied:
            fixed[src_cr[0]] = src_cr[1]
            _STATE["queens_fixed"][src_cr[0]] = src_cr[1]

    # Step 2 of a two-turn move: tap the destination square.
    if _STATE["queens_pending"] is not None:
        p_board, src_cr, dst_cr = _STATE["queens_pending"]
        _STATE["queens_pending"] = None
        if prev_was_us and p_board == board:
            _STATE["queens_verify"] = (board, src_cr, dst_cr)
            xy = MP.cell_center(board, 8, 8, dst_cr[1] - 1, dst_cr[0] - 1)
            return _safe_tap(obs, bgr, xy)

    # Filter any stale fixed constraints that are no longer occupied.
    valid_fixed = {c: r for c, r in fixed.items() if (c, r) in occupied}
    target = queens.solve(valid_fixed, occupied)
    if target is None:
        return None

    target_set: Set[QueenPos] = {(col, row) for col, row in enumerate(target, 1)}
    to_move = sorted(occupied - target_set)
    needed = sorted(target_set - occupied)
    if not to_move or not needed:
        if not _STATE["queens_wait_done"]:
            _STATE["queens_wait_done"] = True
            return {"id": obs["id"], "op": "wait"}
        return None

    _STATE["queens_wait_done"] = False
    # Prefer moving a queen within its own column if possible, else nearest destination.
    pair = None
    needed_by_col = {c: r for c, r in needed}
    for sc, sr in to_move:
        if sc in needed_by_col:
            pair = ((sc, sr), (sc, needed_by_col[sc]))
            break
    if pair is None:
        src_cr = to_move[0]
        dst_cr = min(needed, key=lambda p: abs(p[0] - src_cr[0]) + abs(p[1] - src_cr[1]))
        pair = (src_cr, dst_cr)

    src_cr, dst_cr = pair
    _STATE["queens_pending"] = (board, src_cr, dst_cr)
    xy = MP.cell_center(board, 8, 8, src_cr[1] - 1, src_cr[0] - 1)
    return _safe_tap(obs, bgr, xy)


# ---------------- Automatic 3x3 / 4x4 Sliding-Tile detection & A*/IDA* solving ----------------

def _sliding_grid_score(bgr: np.ndarray, board: Box, n: int) -> Tuple[float, Optional[Tuple[int, int]]]:
    """Score how closely `board` matches an n x n sliding-tile picture puzzle with 1 empty slot."""
    x, y, bw, bh = board
    if bw < 180 or bh < 180 or not (0.86 <= bw / max(bh, 1) <= 1.16):
        return 0.0, None
    roi_gray = cv2.cvtColor(bgr[y:y + bh, x:x + bw], cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = np.abs(cv2.Sobel(roi_gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(roi_gray, cv2.CV_32F, 0, 1, ksize=3))
    cw_f, ch_f = bw / float(n), bh / float(n)
    band = max(1, int(min(cw_f, ch_f) * 0.07))
    v_seam = float(np.mean([
        gx[:, max(0, int(round(c * cw_f)) - band):min(bw, int(round(c * cw_f)) + band + 1)].mean()
        for c in range(1, n)
    ]))
    h_seam = float(np.mean([
        gy[max(0, int(round(r * ch_f)) - band):min(bh, int(round(r * ch_f)) + band + 1), :].mean()
        for r in range(1, n)
    ]))
    seam_ratio = min(v_seam / (float(gx.mean()) + 1e-3), h_seam / (float(gy.mean()) + 1e-3))
    if seam_ratio < 1.35:
        return 0.0, None

    pad = max(3, int(min(cw_f, ch_f) * 0.12))
    cells = MP.split_cells(bgr, board, n, n, pad=pad)
    if any(c.size == 0 for row in cells for c in row):
        return 0.0, None

    stds: List[Tuple[float, Tuple[int, int]]] = []
    for r in range(n):
        for c in range(n):
            gcell = cv2.cvtColor(cells[r][c], cv2.COLOR_BGR2GRAY).astype(np.float32)
            stds.append((float(gcell.std()), (r, c)))
    stds.sort(key=lambda t: t[0])

    # Must have EXACTLY ONE notably flat empty slot and N^2-1 richly textured tiles
    # (rejects uniform 3x3 LED keypads where all 9 buttons have similar texture).
    s0, empty_rc = stds[0]
    s1 = stds[1][0]
    s_med = float(np.median([t[0] for t in stds[1:]]))
    if s1 < 18.0 or s_med < 22.0:
        return 0.0, None
    flat_ratio = s0 / max(s1, 1e-3)
    if flat_ratio > 0.42:
        return 0.0, None

    # Tiles should be visually distinct from each other (picture puzzle, not identical buttons).
    tile_means = [
        cv2.resize(cells[r][c], (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
        for r in range(n) for c in range(n) if (r, c) != empty_rc
    ]
    pair_diffs = [
        float(np.abs(tile_means[i] - tile_means[j]).mean())
        for i in range(len(tile_means)) for j in range(i + 1, len(tile_means))
    ]
    if not pair_diffs or float(np.median(pair_diffs)) < 16.0:
        return 0.0, None

    score = seam_ratio * (1.0 - flat_ratio) * min(2.0, s_med / 28.0)
    return score, empty_rc


def locate_sliding(obs, bgr: np.ndarray) -> Optional[Tuple[Box, int, Tuple[int, int]]]:
    """Automatically detect an active 3x3 or 4x4 sliding-tile puzzle -> (board, n, empty_rc) or None."""
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3:
        return None
    h, w = bgr.shape[:2]
    if min(h, w) < 200:
        return None

    # Require active minigame HUD ('Solve the puzzle' flanking cyan buttons) on live frames
    # to guarantee zero false positives on normal rooms, cabinets, windows, and close-ups.
    if not (isinstance(obs, dict) and obs.get("simulated")):
        from models.lockpick import _has_active_minigame_hud
        if not _has_active_minigame_hud(bgr):
            return None

    play_h = int(h * 0.86)
    roi = bgr[:play_h, :]
    boxes: List[Box] = []
    b0 = MP.detect_board(roi, min_area_frac=0.09)
    if b0 is not None:
        boxes.append(b0)

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    for lo, hi in ((40, 120), (80, 200)):
        edges = cv2.Canny(gray, lo, hi)
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((19, 19), np.uint8))
        cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            bx, by, bw, bh = cv2.boundingRect(c)
            area = bw * bh
            if 0.09 * h * w <= area <= 0.68 * h * w and 0.85 <= bw / max(bh, 1) <= 1.18:
                boxes.append((int(bx), int(by), int(bw), int(bh)))

    best_score, best_out = 1.05, None
    for box in boxes:
        for n in (3, 4):
            sc, empty_rc = _sliding_grid_score(bgr, box, n)
            if sc > best_score and empty_rc is not None:
                best_score = sc
                best_out = (box, n, empty_rc)
    return best_out


def _decide_sliding(obs: dict, bgr: np.ndarray, board: Box, n: int, empty_rc: Tuple[int, int]) -> Optional[dict]:
    plan_key = f"auto_sliding_{n}x{n}_{board[0]}_{board[1]}"
    prev = obs.get("previous")
    prev_ok = (
        isinstance(prev, dict)
        and str(prev.get("policy", "")).endswith("puzzles:decide")
        and float(prev.get("change", 0.0)) >= 0.002
    )
    cached = _STATE["sliding_plan"]
    if cached is not None and cached[0] == plan_key and cached[1] and prev_ok:
        plan = cached[1]
        r, c = plan.pop(0)
        if not plan:
            _STATE["sliding_plan"] = None
        xy = MP.cell_center(board, n, n, r, c)
        return _safe_tap(obs, bgr, xy)

    pad = max(4, int(min(board[2], board[3]) / float(n) * 0.08))
    cells = MP.split_cells(bgr, board, n, n, pad=pad)
    state = MP.sliding_image_order(cells, empty_rc)
    solver = sliding.SlidingPuzzle(n, n)
    if not solver.is_solvable(tuple(v for row in state for v in row)):
        return None
    moves = solver.solve(state)
    if not moves:
        _STATE["sliding_plan"] = None
        return None
    first = moves[0]
    _STATE["sliding_plan"] = (plan_key, list(moves[1:]))
    xy = MP.cell_center(board, n, n, first[0], first[1])
    return _safe_tap(obs, bgr, xy)


# ---------------- Registered episode puzzles (pipes, sliding, lights, queens) ----------------

def _match_registered(obs: dict, bgr: np.ndarray) -> Optional[Tuple[str, dict]]:
    mgs = _load_episode_minigames(obs.get("episode"))
    if not mgs:
        return None

    templates = _load_templates()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    for name, cfg in mgs.items():
        if name in templates:
            tg = cv2.cvtColor(templates[name], cv2.COLOR_BGR2GRAY)
            if tg.shape[0] < gray.shape[0] and tg.shape[1] < gray.shape[1]:
                score = float(cv2.minMaxLoc(cv2.matchTemplate(gray, tg, cv2.TM_CCOEFF_NORMED))[1])
                if score >= 0.80:
                    return name, cfg

    fp = _decode_scene(obs)
    if fp is not None:
        for name, cfg in mgs.items():
            if "fp" in cfg and len(cfg["fp"]) == len(fp):
                if scene_distance(cfg["fp"], fp) <= 0.05:
                    return name, cfg
    return None


def _decide_registered(obs: dict, bgr: np.ndarray, name: str, cfg: dict) -> Optional[dict]:
    ptype = cfg.get("type")
    board = tuple(int(v) for v in cfg["board"]) if "board" in cfg else MP.detect_board(bgr)
    if board is None:
        return None

    if ptype == "queens":
        return _decide_queens(obs, bgr, board, fixed_cfg=cfg.get("fixed"))

    rows, cols = int(cfg.get("rows", 0)), int(cfg.get("cols", 0))
    if rows <= 0 or cols <= 0:
        return None

    if ptype == "lights":
        state = MP.parse_lights(bgr, board, rows, cols)
        moves = lights_out.solve(state, target=cfg.get("target"))
        if not moves:
            return None
        xy = MP.cell_center(board, rows, cols, moves[0][0], moves[0][1])
        return _safe_tap(obs, bgr, xy)

    if ptype == "pipes":
        grid, rot = MP.parse_pipes(bgr, board, rows, cols)
        open_edges = {tuple(int(v) for v in e) for e in cfg.get("open_edges", [])}
        clicks = pipes.solve(grid, rot, open_edges)
        if clicks is None:
            return None
        for r in range(rows):
            for c in range(cols):
                if clicks[r][c] > 0:
                    xy = MP.cell_center(board, rows, cols, r, c)
                    return _safe_tap(obs, bgr, xy)
        return None

    if ptype == "sliding":
        prev = obs.get("previous")
        prev_ok = (
            isinstance(prev, dict)
            and str(prev.get("policy", "")).endswith("puzzles:decide")
            and float(prev.get("change", 0.0)) >= 0.002
        )
        cached = _STATE["sliding_plan"]
        if cached is not None and cached[0] == name and cached[1] and prev_ok:
            plan = cached[1]
            r, c = plan.pop(0)
            if not plan:
                _STATE["sliding_plan"] = None
            xy = MP.cell_center(board, rows, cols, r, c)
            return _safe_tap(obs, bgr, xy)

        cells = MP.split_cells(bgr, board, rows, cols)
        empty = min(((r, c) for r in range(rows) for c in range(cols)), key=lambda p: float(cells[p[0]][p[1]].std()))
        if "preview" in cfg:
            px, py, pw, ph = [int(v) for v in cfg["preview"]]
            state = MP.match_to_preview(cells, bgr[py:py + ph, px:px + pw], empty)
        else:
            state = MP.sliding_image_order(cells, empty)
        moves = sliding.solve(state)
        if not moves:
            _STATE["sliding_plan"] = None
            return None
        first = moves[0]
        _STATE["sliding_plan"] = (name, list(moves[1:]))
        xy = MP.cell_center(board, rows, cols, first[0], first[1])
        return _safe_tap(obs, bgr, xy)

    return None


def decide(obs, bgr):
    """Return a single exact-solver action if a recognized puzzle is visible, else None."""
    if not isinstance(obs, dict) or bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3:
        return None

    _sync_session(obs)
    key = _scene_key(obs)
    prev = obs.get("previous")
    if (
        key
        and _STATE["queens_pending"] is None
        and _STATE["queens_verify"] is None
        and isinstance(prev, dict)
        and str(prev.get("policy", "")).endswith("puzzles:decide")
        and isinstance(prev.get("action"), dict)
        and prev["action"].get("op") == "tap"
    ):
        if float(prev.get("change", 0.0)) < 0.0015:
            stalls = _STATE["stalls"]
            stalls[key] = stalls.get(key, 0) + 1
            if stalls[key] >= 2:
                _STATE["blacklisted"].add(key)
        else:
            _STATE["stalls"][key] = 0

    if key and key in _STATE["blacklisted"]:
        return None

    # 1) Registered episode puzzle (template or scene fingerprint match).
    reg = _match_registered(obs, bgr)
    if reg is not None:
        name, cfg = reg
        from evaluation.metrics import puzzle
        puzzle(name)
        action = _decide_registered(obs, bgr, name, cfg)
        if action is not None:
            return action

    # 2) Automatic 8x8 Queens chessboard detection.
    q_board = locate_queens(obs, bgr)
    if q_board is not None:
        from evaluation.metrics import puzzle
        puzzle("queens")
        return _decide_queens(obs, bgr, q_board)

    # 3) Automatic 3x3 / 4x4 Sliding-Tile puzzle detection + exact A*/IDA* solver.
    sl = locate_sliding(obs, bgr)
    if sl is not None:
        from evaluation.metrics import puzzle
        puzzle("sliding")
        s_board, s_n, s_empty = sl
        return _decide_sliding(obs, bgr, s_board, s_n, s_empty)

    return None
