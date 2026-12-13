"""Lights-Out visual board detector and GF(2) exact solver policy."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from bridge.schema import reserved
from perception.minigame_parsers import cell_center, detect_board, parse_lights, split_cells
from solvers import REGISTRY

Box = Tuple[int, int, int, int]
GridConfig = Tuple[Box, int, int]

# Session-scoped false-positive guard: reset automatically whenever session id changes.
_STATE: Dict[str, object] = {"session": None, "blacklisted": set(), "stalls": {}}


def _sync_session(obs: dict) -> None:
    obs_id = obs.get("id", "")
    session = obs_id.split("/")[0] if "/" in obs_id else obs_id
    if _STATE["session"] != session:
        _STATE["session"] = session
        _STATE["blacklisted"] = set()
        _STATE["stalls"] = {}


def _scene_key(obs: dict) -> Tuple[str, ...]:
    sc = obs.get("scene")
    return tuple(sc[:32]) if isinstance(sc, list) else ()


def _candidate_boxes(bgr: np.ndarray) -> List[Box]:
    """Collect plausible rectangular board bounding boxes inside the gameplay area."""
    h, w = bgr.shape[:2]
    if min(h, w) < 120:
        return []
    play_h = int(h * 0.88)
    roi = bgr[:play_h, :]
    boxes: List[Box] = []

    b0 = detect_board(roi, min_area_frac=0.05)
    if b0 is not None:
        boxes.append(b0)

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    # Multi-threshold contour search captures clean framed or high-contrast tile grids.
    for low, high in ((40, 120), (80, 200)):
        edges = cv2.Canny(gray, low, high)
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            x, y, bw, bh = cv2.boundingRect(c)
            area = bw * bh
            if 0.05 * h * w <= area <= 0.72 * h * w and 0.65 <= bw / max(bh, 1) <= 1.55:
                boxes.append((int(x), int(y), int(bw), int(bh)))

    # Connected bright-tile hull (handles boards drawn on dark uniform backgrounds).
    hsv_v = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 2]
    thr = max(140, int(hsv_v.mean() + 1.2 * hsv_v.std()))
    _, mask = cv2.threshold(hsv_v, thr, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        xs, ys, x2s, y2s = [], [], [], []
        for c in cnts:
            x, y, bw, bh = cv2.boundingRect(c)
            if 20 <= bw <= w * 0.45 and 20 <= bh <= h * 0.45:
                xs.append(x); ys.append(y); x2s.append(x + bw); y2s.append(y + bh)
        if xs:
            bx, by, bw, bh = min(xs), min(ys), max(x2s) - min(xs), max(y2s) - min(ys)
            area = bw * bh
            if 0.05 * h * w <= area <= 0.72 * h * w and 0.65 <= bw / max(bh, 1) <= 1.55:
                boxes.append((int(bx), int(by), int(bw), int(bh)))

    # Deduplicate near-identical boxes.
    unique: List[Box] = []
    for box in boxes:
        if not any(
            abs(box[0] - u[0]) <= 12 and abs(box[1] - u[1]) <= 12
            and abs(box[2] - u[2]) <= 16 and abs(box[3] - u[3]) <= 16
            for u in unique
        ):
            unique.append(box)
    return unique


def _evaluate_grid(bgr: np.ndarray, board: Box, rows: int, cols: int) -> Optional[float]:
    """Score how strongly `board` matches an active (rows x cols) Lights-Out tile grid."""
    x, y, bw, bh = board
    cw, ch = bw / cols, bh / rows
    if cw < 24 or ch < 24:
        return None
    cell_aspect = cw / ch
    if not (0.78 <= cell_aspect <= 1.28):
        return None

    cells = split_cells(bgr, board, rows, cols, pad=max(2, int(min(cw, ch) * 0.08)))
    if any(c.size == 0 for row in cells for c in row):
        return None

    means = np.zeros((rows, cols), dtype=np.float32)
    stds = np.zeros((rows, cols), dtype=np.float32)
    for r in range(rows):
        for c in range(cols):
            cell = cells[r][c]
            ch_i, cw_i = cell.shape[:2]
            my, mx = max(1, ch_i // 5), max(1, cw_i // 5)
            core = cell[my:ch_i - my, mx:cw_i - mx]
            if core.size == 0:
                core = cell
            v = cv2.cvtColor(core, cv2.COLOR_BGR2HSV)[:, :, 2].astype(np.float32)
            means[r, c] = float(v.mean())
            stds[r, c] = float(v.std())

    flat = means.flatten()
    lo_val, hi_val = float(flat.min()), float(flat.max())
    if hi_val - lo_val < 55.0:
        return None

    # 1D 2-means clustering of tile brightness into OFF / ON states.
    c0, c1 = lo_val, hi_val
    for _ in range(6):
        mid = 0.5 * (c0 + c1)
        off = flat[flat <= mid]
        on = flat[flat > mid]
        if off.size == 0 or on.size == 0:
            return None
        c0, c1 = float(off.mean()), float(on.mean())

    gap = c1 - c0
    if gap < 55.0:
        return None
    within_std = max(float(off.std()), float(on.std()))
    if within_std > 0.30 * gap:
        return None

    # Tiles should be internally cleaner than natural cluttered scenes.
    if float(np.median(stds)) > 36.0:
        return None

    # Verify crisp 2D grid boundaries along internal row/column seams.
    roi_gray = cv2.cvtColor(bgr[y:y + bh, x:x + bw], cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = np.abs(cv2.Sobel(roi_gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(roi_gray, cv2.CV_32F, 0, 1, ksize=3))

    band = max(2, int(min(cw, ch) * 0.08))
    v_seams = []
    for c in range(1, cols):
        sx = int(round(c * cw))
        v_seams.append(float(gx[:, max(0, sx - band):min(bw, sx + band + 1)].mean()))
    h_seams = []
    for r in range(1, rows):
        sy = int(round(r * ch))
        h_seams.append(float(gy[max(0, sy - band):min(bh, sy + band + 1), :].mean()))

    interior_x = float(gx.mean()) + 1e-3
    interior_y = float(gy.mean()) + 1e-3
    seam_ratio_x = float(np.mean(v_seams)) / interior_x
    seam_ratio_y = float(np.mean(h_seams)) / interior_y

    # Also verify 2D pattern variation (not a 1D vertical/horizontal gradient strip).
    bits = (means > 0.5 * (c0 + c1)).astype(np.int32)
    h_transitions = int(np.abs(np.diff(bits, axis=1)).sum())
    v_transitions = int(np.abs(np.diff(bits, axis=0)).sum())
    if min(seam_ratio_x, seam_ratio_y) < 1.35:
        return None
    if h_transitions == 0 and v_transitions == 0:
        return None

    # Confirm GF(2) solvability on the parsed state.
    state = parse_lights(bgr, board, rows, cols)
    if not any(v == 1 for row in state for v in row):
        return None
    moves = REGISTRY["lights"](state)
    if not moves:
        return None

    # Higher score = stronger grid seams, cleaner bimodal gap, tighter tile uniformity.
    return float(
        (gap / 255.0) * 3.0
        + min(seam_ratio_x, seam_ratio_y)
        - (within_std / max(gap, 1.0)) * 2.0
        - (float(np.median(stds)) / 100.0)
    )


def locate(obs, bgr) -> Optional[GridConfig]:
    """Detect an active Lights-Out puzzle board -> ((x, y, w, h), rows, cols) or None."""
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3:
        return None

    size = obs.get("size") if isinstance(obs, dict) else None
    if not size:
        size = [int(bgr.shape[1]), int(bgr.shape[0])]

    best_score = 2.0
    best_cfg: Optional[GridConfig] = None
    for box in _candidate_boxes(bgr):
        for rows, cols in ((3, 3), (4, 4), (5, 5)):
            sc = _evaluate_grid(bgr, box, rows, cols)
            if sc is not None and sc > best_score:
                # Ensure the top planned tap is not inside a reserved HUD area.
                state = parse_lights(bgr, box, rows, cols)
                moves = REGISTRY["lights"](state)
                if moves:
                    tx, ty = cell_center(box, rows, cols, moves[0][0], moves[0][1])
                    if not reserved(int(tx), int(ty), size):
                        best_score = sc
                        best_cfg = (box, rows, cols)
    return best_cfg


def decide(obs, bgr):
    _sync_session(obs)
    key = _scene_key(obs)
    prev = obs.get("previous")
    if (
        key
        and isinstance(prev, dict)
        and str(prev.get("policy", "")).endswith("lights:decide")
        and isinstance(prev.get("action"), dict)
        and prev["action"].get("op") == "tap"
    ):
        if float(prev.get("change", 0.0)) < 0.002:
            stalls = _STATE["stalls"]
            stalls[key] = stalls.get(key, 0) + 1
            if stalls[key] >= 2:
                _STATE["blacklisted"].add(key)
        else:
            _STATE["stalls"][key] = 0

    if key and key in _STATE["blacklisted"]:
        return None

    config = locate(obs, bgr)
    if config is None:
        return None
    board, rows, cols = config
    state = parse_lights(bgr, board, rows, cols)
    moves = REGISTRY["lights"](state)
    if not moves:
        return {"op": "stop", "id": obs["id"]}
    r, c = moves[0]
    xy = [int(v) for v in cell_center(board, rows, cols, r, c)]
    size = obs.get("size") or [int(bgr.shape[1]), int(bgr.shape[0])]
    if not (0 <= xy[0] < size[0] and 0 <= xy[1] < size[1]) or reserved(xy[0], xy[1], size):
        return None
    return {"op": "tap", "id": obs["id"], "xy": xy}

