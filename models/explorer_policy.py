"""Stateful online frontier-exploration, inventory-use, and BFS navigation policy.

Designed natively for `main.py live`: returns exactly one validated action dict
per `decide(obs, bgr)` call while maintaining a session-scoped Knowledge Graph
of discovered scenes, portals, local hotspots, and tried inventory pairs.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import cv2
import numpy as np

from bridge.schema import CONFIG, reserved
from models.ranker import AFFORDANCE_MODEL, _get_advisor, extract_features, visual_scores
from perception.screen import THUMB, diff_regions, scene_distance

Point = Tuple[int, int]
_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class HotspotInfo:
    point: Point
    kind: str = "dead"              # dead | salient_target | hotspot | portal | item | consumed
    leads_to: Optional[str] = None
    tried_items: Set[str] = field(default_factory=set)
    portal_fails: int = 0


@dataclass
class SceneNode:
    id: str
    fp: List[int]
    is_modal: bool = False
    untried: List[Point] = field(default_factory=list)          # Tier 1: VLM + blobs + top salient
    sweep_untried: List[Point] = field(default_factory=list)    # Tier 2: low-saliency exhaustive fallback
    priority_diff: Set[Point] = field(default_factory=set)      # diff-region points allowed near prior taps
    diff_requeues: Dict[Tuple[int, int], int] = field(default_factory=dict)  # prevents toggle-switch loops
    tried: List[Point] = field(default_factory=list)
    salient_set: Set[Point] = field(default_factory=set)
    hotspots: Dict[Point, HotspotInfo] = field(default_factory=dict)
    parent: Optional[str] = None
    visits: int = 0
    escape_idx: int = 0
    dry_streak: int = 0
    paused_at_items: Optional[int] = None   # item count when a dry close-up modal was paused


@dataclass
class SessionState:
    session_id: str
    graph_path: Optional[Path] = None
    scenes: Dict[str, SceneNode] = field(default_factory=dict)
    last_scene_id: Optional[str] = None
    last_frame: Optional[np.ndarray] = None
    last_inv: Dict[str, Point] = field(default_factory=dict)
    pre_select_inv: Optional[Dict[str, Point]] = None          # clean cursor-free inventory before select_item
    held_slot_pt: Optional[Point] = None                        # inventory slot to tap to drop a held item
    last_meta: Optional[dict] = None
    prev_cursor_pt: Optional[Point] = None
    pending_item_use: Optional[Tuple[str, str, Point]] = None   # (scene_id, item_id, target_pt)
    item_order: List[str] = field(default_factory=list)         # newest acquired items last
    vlm_pair_cache: Dict[Tuple[str, Tuple[str, ...]], List[Tuple[str, Point]]] = field(default_factory=dict)
    stagnant_steps: int = 0


_SESSION: Optional[SessionState] = None


def reset_state() -> None:
    """Clear session memory (useful in tests)."""
    global _SESSION
    _SESSION = None


def _graph_path(obs: dict) -> Optional[Path]:
    if obs.get("simulated") or os.getenv("TRICKY_NO_PERSIST", "").strip().lower() in ("1", "true", "yes"):
        return None
    ep = obs.get("episode")
    if ep is None:
        return None
    split = str(obs.get("split") or "probe")
    return _ROOT / "data" / "live" / "graphs" / f"ep{int(ep):02d}_{split}_graph.json"


def _save_graph(state: SessionState) -> None:
    if state.graph_path is None:
        return
    try:
        state.graph_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "scenes": {
                sid: {
                    "id": s.id,
                    "fp": s.fp,
                    "is_modal": s.is_modal,
                    "untried": [list(p) for p in s.untried],
                    "sweep_untried": [list(p) for p in s.sweep_untried],
                    "tried": [list(p) for p in s.tried],
                    "salient_set": [list(p) for p in s.salient_set],
                    "parent": s.parent,
                    "visits": s.visits,
                    "escape_idx": s.escape_idx,
                    "dry_streak": s.dry_streak,
                    "paused_at_items": s.paused_at_items,
                    "hotspots": {
                        f"{pt[0]},{pt[1]}": {
                            "point": [pt[0], pt[1]],
                            "kind": hs.kind,
                            "leads_to": hs.leads_to,
                            "tried_items": sorted(hs.tried_items),
                            "portal_fails": hs.portal_fails,
                        }
                        for pt, hs in s.hotspots.items()
                    },
                }
                for sid, s in state.scenes.items()
            }
        }
        state.graph_path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    except Exception:
        pass


def _load_graph(state: SessionState) -> None:
    if state.graph_path is None or not state.graph_path.is_file():
        return
    try:
        data = json.loads(state.graph_path.read_text(encoding="utf-8"))
        for sid, raw in (data.get("scenes") or {}).items():
            hs_map: Dict[Point, HotspotInfo] = {}
            for hraw in (raw.get("hotspots") or {}).values():
                pt = (int(hraw["point"][0]), int(hraw["point"][1]))
                hs_map[pt] = HotspotInfo(
                    point=pt,
                    kind=str(hraw.get("kind", "dead")),
                    leads_to=hraw.get("leads_to"),
                    tried_items=set(hraw.get("tried_items") or []),
                    portal_fails=int(hraw.get("portal_fails", 0)),
                )
            state.scenes[sid] = SceneNode(
                id=str(raw.get("id", sid)),
                fp=[int(v) for v in raw.get("fp", [])],
                is_modal=bool(raw.get("is_modal", False)),
                untried=[(int(p[0]), int(p[1])) for p in (raw.get("untried") or [])],
                sweep_untried=[(int(p[0]), int(p[1])) for p in (raw.get("sweep_untried") or [])],
                tried=[(int(p[0]), int(p[1])) for p in (raw.get("tried") or [])],
                salient_set={(int(p[0]), int(p[1])) for p in (raw.get("salient_set") or [])},
                hotspots=hs_map,
                parent=raw.get("parent"),
                visits=int(raw.get("visits", 0)),
                escape_idx=int(raw.get("escape_idx", 0)),
                dry_streak=int(raw.get("dry_streak", 0)),
                paused_at_items=raw.get("paused_at_items"),
            )
    except Exception:
        state.scenes.clear()


def _get_session(obs: dict) -> SessionState:
    global _SESSION
    obs_id = obs.get("id", "")
    sid = obs_id.split("/")[0] if "/" in obs_id else obs_id
    if _SESSION is None or _SESSION.session_id != sid:
        gp = _graph_path(obs)
        _SESSION = SessionState(session_id=sid, graph_path=gp)
        _load_graph(_SESSION)
    return _SESSION


def _size(obs: dict, bgr: np.ndarray) -> Tuple[int, int]:
    sz = obs.get("size")
    if isinstance(sz, (list, tuple)) and len(sz) == 2:
        return int(sz[0]), int(sz[1])
    return int(bgr.shape[1]), int(bgr.shape[0])


def _safe_tap(obs: dict, bgr: np.ndarray, pt: Point) -> Optional[dict]:
    w, h = _size(obs, bgr)
    x, y = int(pt[0]), int(pt[1])
    if not (0 <= x < w and 0 <= y < h) or reserved(x, y, (w, h)):
        return None
    return {"id": obs["id"], "op": "tap", "xy": [x, y]}


def _inventory_bar_box(w: int, h: int) -> Tuple[int, int, int, int]:
    bx, by, bw, bh = CONFIG["inventory_bar"]
    return (
        round(bx * w / 1600),
        round(by * h / 900),
        round(bw * w / 1600),
        round(bh * h / 900),
    )


def _in_inventory_bar(pt: Point, w: int, h: int) -> bool:
    bx, by, bw, bh = _inventory_bar_box(w, h)
    return bx <= pt[0] <= bx + bw and by <= pt[1] <= by + bh


def _in_hud_control(pt: Point, w: int, h: int) -> bool:
    """Avoid accidental clicks on bottom-left Menu button and bottom-right Back button."""
    u = pt[0] / max(w - 1, 1)
    v = pt[1] / max(h - 1, 1)
    if v >= 0.865 and (0.05 <= u <= 0.155 or 0.88 <= u <= 0.98):
        return True
    return False


def _fingerprint(obs: dict, bgr: np.ndarray) -> List[int]:
    sc = obs.get("scene")
    if isinstance(sc, list) and sc:
        try:
            return [int(v, 16) if isinstance(v, str) else int(v) for v in sc]
        except ValueError:
            pass
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    t = cv2.resize(g, THUMB, interpolation=cv2.INTER_AREA)
    return [int(v) for v in t.flatten()]


def _inventory_map(obs: dict) -> Dict[str, Point]:
    out: Dict[str, Point] = {}
    for entry in obs.get("inventory") or []:
        if isinstance(entry, dict) and "item" in entry and "xy" in entry:
            xy = entry["xy"]
            if isinstance(xy, (list, tuple)) and len(xy) == 2:
                out[str(entry["item"])] = (int(xy[0]), int(xy[1]))
    return out


def _scenes_match(f1: List[int], f2: List[int]) -> Tuple[bool, float]:
    """Check whether two 32x18 thumbnails represent the same room/view."""
    if len(f1) != len(f2):
        return False, 1.0
    a = np.asarray(f1, dtype=np.float32)
    b = np.asarray(f2, dtype=np.float32)
    diff = np.abs(a - b)
    mean_d = float(diff.mean() / 255.0)
    changed_frac = float((diff > 24.0).mean())
    return (mean_d <= 0.028 and changed_frac <= 0.14), mean_d


def _find_or_create_scene(state: SessionState, obs: dict, bgr: np.ndarray, parent_id: Optional[str]) -> Tuple[SceneNode, bool]:
    fp = _fingerprint(obs, bgr)
    best, best_d = None, 1e9
    for node in state.scenes.values():
        matched, d = _scenes_match(node.fp, fp)
        if matched and d < best_d:
            best, best_d = node, d
    if best is not None:
        return best, False

    sid = f"S{len(state.scenes):02d}"
    is_modal = _detect_closeup_box(bgr) is not None
    node = SceneNode(id=sid, fp=fp, is_modal=is_modal, parent=parent_id)
    primary, sweep, salient = _build_candidates(obs, bgr)
    node.untried = primary
    node.sweep_untried = sweep
    node.salient_set = salient
    state.scenes[sid] = node
    return node, True


def _detect_closeup_box(bgr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Detect Tricky Doors' framed close-up modal (bright-bordered box over dimmed background)."""
    h, w = bgr.shape[:2]
    if min(h, w) < 200:
        return None
    play_h = int(h * 0.87)
    roi = bgr[:play_h, :]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # Check if the outer left/right margins are noticeably dimmed (characteristic of a modal).
    margin_w = max(12, int(w * 0.08))
    left_m = float(gray[int(h * 0.12):int(h * 0.82), :margin_w].mean())
    right_m = float(gray[int(h * 0.12):int(h * 0.82), w - margin_w:].mean())
    center_m = float(gray[int(h * 0.15):int(h * 0.80), int(w * 0.20):int(w * 0.80)].mean())
    if center_m < max(left_m, right_m) + 18.0:
        return None

    edges = cv2.Canny(gray, 50, 150)
    # RETR_LIST finds nested foreground modals inside dimmed outer modals.
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    best, best_score = None, -1.0
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        area = bw * bh
        if not (0.14 * w * h <= area <= 0.76 * w * h):
            continue
        if x < int(w * 0.04) or (x + bw) > int(w * 0.96) or y < int(h * 0.04):
            continue
        if bw < int(w * 0.25) or bh < int(h * 0.25):
            continue
        top_e = float(edges[max(0, y - 2):min(play_h, y + 3), x:x + bw].mean())
        bot_e = float(edges[max(0, y + bh - 3):min(play_h, y + bh + 2), x:x + bw].mean())
        lft_e = float(edges[y:y + bh, max(0, x - 2):min(w, x + 3)].mean())
        rgt_e = float(edges[y:y + bh, max(0, x + bw - 3):min(w, x + bw + 2)].mean())
        if min(top_e, bot_e, lft_e, rgt_e) >= 35.0:
            inner = float(gray[y + 10:y + bh - 10, x + 10:x + bw - 10].mean())
            if inner > max(left_m, right_m) + 20.0 and inner > best_score:
                best_score = inner
                best = (int(x), int(y), int(bw), int(bh))
    return best


def _extract_blob_centroids(bgr: np.ndarray, w: int, h: int, max_blobs: int = 24,
                            clip_box: Optional[Tuple[int, int, int, int]] = None) -> List[Point]:
    """Detect compact interactive objects via CLAHE + locally normalized corner/Lab 2D NMS peaks.

    Local normalization prevents a single bright region (e.g., a lit window in a dark room)
    from drowning out small dark-room mechanisms like wall switches, keyholes, or handles.
    """
    play_h = int(h * 0.87)
    top_y = int(h * (0.085 if clip_box is not None else 0.04))
    if clip_box is not None:
        cx0, cy0, cbw, cbh = clip_box
        pad = max(8, int(0.02 * min(cbw, cbh)))
        x0, y0 = max(0, cx0 + pad), max(top_y, cy0 + pad)
        x1, y1 = min(w, cx0 + cbw - pad), min(play_h, cy0 + cbh - pad)
    else:
        x0, y0, x1, y1 = 0, top_y, w, play_h
    if x1 - x0 < 40 or y1 - y0 < 40:
        return []

    roi = bgr[y0:y1, x0:x1]
    rw, rh = x1 - x0, y1 - y0
    scale = min(1.0, 480.0 / max(rw, 1))
    sw, sh = max(32, int(round(rw * scale))), max(32, int(round(rh * scale)))
    small = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_AREA)

    # Cue 1: CLAHE-enhanced Shi-Tomasi corner energy (keys, wall switches, handles, latches).
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray).astype(np.float32)
    corners = np.sqrt(np.maximum(cv2.cornerMinEigenVal(clahe, blockSize=3, ksize=3), 0.0))

    # Cue 2: Center-surround CIELAB color contrast (bright/colored interactive objects).
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_c = np.linalg.norm(cv2.GaussianBlur(lab, (5, 5), 0) - cv2.GaussianBlur(lab, (25, 25), 0), axis=2)

    def _local_norm(m: np.ndarray) -> np.ndarray:
        loc_m = cv2.GaussianBlur(m, (41, 41), 0)
        return np.maximum(0.0, m - loc_m) / (float(m.std()) + 1e-3)

    smap = cv2.GaussianBlur(0.55 * _local_norm(corners) + 0.45 * _local_norm(lab_c), (7, 7), 0)

    # 2D Non-Maximum Suppression peaks across the ROI.
    k = max(13, int(round(min(sw, sh) * 0.075)) | 1)
    dil = cv2.dilate(smap, np.ones((k, k), np.uint8))
    thr = float(np.percentile(smap, 90))
    ys, xs = np.where((smap == dil) & (smap > max(thr, 0.4)))

    peaks: List[Tuple[float, Point]] = []
    for py_s, px_s in zip(ys, xs):
        cx = int(round(x0 + px_s / scale))
        cy = int(round(y0 + py_s / scale))
        if (
            x0 <= cx < x1 and y0 <= cy < y1
            and not reserved(cx, cy, (w, h))
            and not _in_inventory_bar((cx, cy), w, h)
            and not _in_hud_control((cx, cy), w, h)
        ):
            peaks.append((float(smap[py_s, px_s]), (cx, cy)))

    peaks.sort(key=lambda t: t[0], reverse=True)
    return _dedup_points([pt for _, pt in peaks], min_dist=max(28.0, 0.035 * min(w, h)))[:max_blobs]


def _diverse_order(points: List[Point], scores: np.ndarray, spread_radius: float) -> List[Point]:
    """Maximal Marginal Relevance ordering: balance high affordance score with spatial coverage."""
    if len(points) <= 1:
        return list(points)
    remaining = list(range(len(points)))
    chosen: List[int] = []
    r2 = spread_radius * spread_radius
    while remaining:
        best_idx = remaining[0]
        best_val = -1e18
        for idx in remaining:
            px, py = points[idx]
            val = float(scores[idx])
            if chosen:
                # Penalize clustering multiple early taps right on top of an already queued region.
                min_d2 = min((px - points[c][0]) ** 2 + (py - points[c][1]) ** 2 for c in chosen)
                if min_d2 < r2:
                    val -= 0.75 * (1.0 - min_d2 / r2)
            if val > best_val:
                best_val = val
                best_idx = idx
        chosen.append(best_idx)
        remaining.remove(best_idx)
    return [points[i] for i in chosen]


def _dedup_points(points: List[Point], min_dist: float) -> List[Point]:
    out: List[Point] = []
    d2 = min_dist * min_dist
    for pt in points:
        if all((pt[0] - q[0]) ** 2 + (pt[1] - q[1]) ** 2 >= d2 for q in out):
            out.append(pt)
    return out


def _build_candidates(obs: dict, bgr: np.ndarray) -> Tuple[List[Point], List[Point], Set[Point]]:
    """Build two-tier prioritized candidates: Tier 1 (VLM + blobs + top salient), Tier 2 (sweep)."""
    w, h = _size(obs, bgr)
    rgb = bgr[:, :, ::-1].copy()
    modal = _detect_closeup_box(bgr)
    top_y = int(h * 0.085)

    def _in_modal(pt: Point) -> bool:
        if modal is None:
            return True
        mx, my, mw, mh = modal
        pad = max(10, int(0.02 * min(mw, mh)))
        return (mx + pad) <= pt[0] <= (mx + mw - pad) and (my + pad) <= pt[1] <= (my + mh - pad)

    vlm_pts: List[Point] = []
    advisor = _get_advisor()
    if advisor is not None:
        try:
            for vx, vy, _ in advisor.suggest_hotspots(bgr, k=10):
                pt = (int(vx), int(vy))
                if (
                    0 <= pt[0] < w and top_y <= pt[1] < h
                    and _in_modal(pt)
                    and not reserved(pt[0], pt[1], (w, h))
                    and not _in_inventory_bar(pt, w, h)
                    and not _in_hud_control(pt, w, h)
                ):
                    vlm_pts.append(pt)
        except Exception:
            vlm_pts = []

    blob_pts = _extract_blob_centroids(bgr, w, h, clip_box=modal)
    raw_cands = [
        (int(p[0]), int(p[1]))
        for p in (obs.get("candidates") or [])
        if isinstance(p, (list, tuple)) and len(p) == 2
        and 0 <= int(p[0]) < w and (top_y if modal is not None else 0) <= int(p[1]) < h
        and _in_modal((int(p[0]), int(p[1])))
        and not reserved(int(p[0]), int(p[1]), (w, h))
        and not _in_inventory_bar((int(p[0]), int(p[1])), w, h)
        and not _in_hud_control((int(p[0]), int(p[1])), w, h)
    ]

    # Also add half-grid offset points into Tier-2 sweep so small switches/handles never hide in 120px holes.
    step = max(40, round(h / 9))
    half_pts = [
        (x, y)
        for y in range(step, int(h * 0.87), step)
        for x in range(step, w - step // 2, step)
        if _in_modal((x, y))
        and not reserved(x, y, (w, h))
        and not _in_inventory_bar((x, y), w, h)
        and not _in_hud_control((x, y), w, h)
    ]

    # Prioritize CLAHE object peaks directly at the front, followed by MMR-diverse grid candidates.
    if raw_cands:
        sc_raw = visual_scores(rgb, raw_cands)
        spread = (0.14 if modal is None else 0.08) * min(w, h)
        ranked_raw = _diverse_order(raw_cands, sc_raw, spread_radius=spread)
    else:
        ranked_raw = []

    if half_pts:
        sc_half = visual_scores(rgb, half_pts)
        ranked_half = [half_pts[int(i)] for i in np.argsort(-sc_half)]
    else:
        ranked_half = []

    all_pts = _dedup_points(vlm_pts + blob_pts + ranked_raw, min_dist=max(22.0, 0.025 * min(w, h)))
    primary_count = max(14 if modal is not None else 28, len(vlm_pts) + len(blob_pts))
    primary = all_pts[:primary_count]
    sweep = _dedup_points(all_pts[primary_count:] + ranked_half, min_dist=max(22.0, 0.025 * min(w, h)))
    salient = set(primary[:16])
    return primary, sweep, salient


def _mask_ui_and_cursors(img: np.ndarray, pts: List[Optional[Point]], w: int, h: int) -> np.ndarray:
    """Zero out game-rendered cursor sprites and the inventory tooltip zone above the bar."""
    out = img.copy()
    sc = h / 1080.0
    dx0, dx1 = int(round(36 * sc)), int(round(68 * sc))
    dy0, dy1 = int(round(36 * sc)), int(round(78 * sc))
    for pt in pts:
        if pt is None:
            continue
        x0, x1 = max(0, pt[0] - dx0), min(w, pt[0] + dx1)
        y0, y1 = max(0, pt[1] - dy0), min(h, pt[1] + dy1)
        out[y0:y1, x0:x1] = 0
    # Mask the floating item-name tooltip strip directly above the inventory bar.
    out[int(h * 0.79):, int(w * 0.25):int(w * 0.75)] = 0
    return out


def _real_change_ratio(prev_bgr: np.ndarray, cur_bgr: np.ndarray, w: int, h: int,
                       prev_cursor: Optional[Point], cur_cursor: Optional[Point]) -> float:
    """Measure scene change excluding top narration banner, bottom HUD/tooltip, and cursor ghosting."""
    if prev_bgr.shape != cur_bgr.shape:
        return 1.0
    top_y = int(h * 0.085)
    play_h = int(h * 0.87)
    a = _mask_ui_and_cursors(prev_bgr, [prev_cursor, cur_cursor], w, h)[top_y:play_h, :]
    b = _mask_ui_and_cursors(cur_bgr, [prev_cursor, cur_cursor], w, h)[top_y:play_h, :]
    ga = cv2.GaussianBlur(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), (7, 7), 0)
    gb = cv2.GaussianBlur(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), (7, 7), 0)
    return float((cv2.absdiff(ga, gb) > 35).mean())


def _diff_targets(prev_bgr: np.ndarray, cur_bgr: np.ndarray, w: int, h: int,
                  prev_cursor: Optional[Point] = None, cur_cursor: Optional[Point] = None) -> List[Point]:
    """Return centers of visually changed regions inside the playable area (excluding narration, tooltip & cursor)."""
    if prev_bgr.shape != cur_bgr.shape:
        return []
    top_y = int(h * 0.085)
    play_h = int(h * 0.87)
    a = _mask_ui_and_cursors(prev_bgr, [prev_cursor], w, h)[top_y:play_h, :]
    b = _mask_ui_and_cursors(cur_bgr, [prev_cursor], w, h)[top_y:play_h, :]
    regs = diff_regions(a, b, min_area=max(120, int(0.00025 * w * h)))
    regs.sort(key=lambda r: r[2] * r[3])
    sc = h / 1080.0
    max_cur_box = int(round(95 * sc))
    pts: List[Point] = []
    for x, y, bw, bh in regs[:6]:
        cx, cy = int(x + bw // 2), int(top_y + y + bh // 2)
        # Skip tiny diff blobs that match only the newly positioned game mouse cursor sprite.
        if cur_cursor is not None and bw <= max_cur_box and bh <= max_cur_box:
            gx, gy = cur_cursor[0] + int(round(16 * sc)), cur_cursor[1] + int(round(24 * sc))
            if abs(cx - gx) <= int(round(40 * sc)) and abs(cy - gy) <= int(round(45 * sc)):
                continue
        # Skip hover/release shadow left behind at the previous cursor location.
        if prev_cursor is not None and bw <= int(round(160 * sc)) and bh <= int(round(160 * sc)):
            if abs(cx - prev_cursor[0]) <= int(round(85 * sc)) and abs(cy - prev_cursor[1]) <= int(round(85 * sc)):
                continue
        if (
            0 <= cx < w and top_y <= cy < play_h
            and not reserved(cx, cy, (w, h))
            and not _in_inventory_bar((cx, cy), w, h)
            and not _in_hud_control((cx, cy), w, h)
        ):
            pts.append((cx, cy))
    return pts


def _queue_diff_point(scene: SceneNode, pt: Point, max_requeues: int = 1) -> None:
    """Queue a diff-region point at most `max_requeues` times per spatial bucket (prevents toggle loops)."""
    bucket = (pt[0] // 45, pt[1] // 45)
    cnt = scene.diff_requeues.get(bucket, 0)
    if cnt >= max_requeues or pt in scene.untried:
        return
    scene.diff_requeues[bucket] = cnt + 1
    scene.untried.insert(0, pt)
    scene.priority_diff.add(pt)


def _process_previous(state: SessionState, obs: dict, bgr: np.ndarray, cur_scene: SceneNode, cur_inv: Dict[str, Point]) -> None:
    """Update the Knowledge Graph based on the outcome of our previous turn."""
    prev = obs.get("previous")
    meta = state.last_meta
    state.last_meta = None

    if not isinstance(prev, dict) or meta is None:
        state.pending_item_use = None
        return
    if not str(prev.get("policy", "")).endswith("explorer_policy:decide"):
        # Another policy (e.g. lights or puzzles) acted; keep graph consistent.
        state.pending_item_use = None
        return

    w, h = _size(obs, bgr)
    prev_act = prev.get("action") if isinstance(prev.get("action"), dict) else {}
    raw_xy = prev_act.get("xy")
    cur_cursor = (int(raw_xy[0]), int(raw_xy[1])) if isinstance(raw_xy, (list, tuple)) and len(raw_xy) == 2 else None
    prev_cursor = state.prev_cursor_pt
    state.prev_cursor_pt = cur_cursor

    change = float(prev.get("change", 0.0))
    real_change = (
        _real_change_ratio(state.last_frame, bgr, w, h, prev_cursor, cur_cursor)
        if state.last_frame is not None else change
    )
    prev_scene = state.scenes.get(meta["scene"])
    kind = meta["kind"]
    scene_changed = prev_scene is not None and cur_scene.id != prev_scene.id

    if kind == "select_item":
        # Ignore cursor-occluded temporary pHash changes while hovering over the inventory bar.
        if scene_changed:
            state.pending_item_use = None
            state.pre_select_inv = None
        return

    if kind == "drop_item":
        state.held_slot_pt = None
        return

    ref_inv = state.pre_select_inv if (kind == "use_item" and state.pre_select_inv is not None) else state.last_inv
    if kind == "use_item":
        state.pre_select_inv = None
    new_items = [it for it in cur_inv if it not in ref_inv]
    lost_items = [it for it in ref_inv if it not in cur_inv]
    for it in new_items:
        if it not in state.item_order:
            state.item_order.append(it)
    if lost_items:
        state.item_order = [it for it in state.item_order if it not in lost_items]

    if new_items or lost_items or scene_changed or real_change >= 0.003:
        state.stagnant_steps = 0
    else:
        state.stagnant_steps += 1

    if kind == "use_item" and prev_scene is not None:
        pt = meta["target"]
        item = meta["item"]
        hs = prev_scene.hotspots.setdefault(pt, HotspotInfo(point=pt, kind="hotspot"))
        hs.tried_items.add(item)
        # In live Tricky Doors, an unused selected item stays attached to the cursor (making its slot
        # appear temporarily empty), so treat live item-use as effective only on real visual/scene change.
        slot_emptied = (item not in cur_inv) or (len(cur_inv) < len(ref_inv))
        effective = scene_changed or real_change >= 0.015 or (bool(obs.get("simulated")) and slot_emptied)
        if effective:
            state.held_slot_pt = None
            hs.kind = "consumed" if slot_emptied else ("portal" if scene_changed else "hotspot")
            if scene_changed:
                hs.leads_to = cur_scene.id
            else:
                _queue_diff_point(cur_scene, pt, max_requeues=2)
                if state.last_frame is not None:
                    for dp in _diff_targets(state.last_frame, bgr, w, h, prev_cursor, cur_cursor):
                        _queue_diff_point(cur_scene, dp, max_requeues=2)
        elif not slot_emptied:
            state.held_slot_pt = None
        return

    if kind == "explore" and prev_scene is not None:
        pt = meta["pt"]
        hs = prev_scene.hotspots.setdefault(pt, HotspotInfo(point=pt))
        productive = False
        if new_items:
            hs.kind = "item"
            productive = True
            # New item acquired -> wake up all paused close-up modals so item can be tested there.
            for sn in state.scenes.values():
                sn.paused_at_items = None
                sn.dry_streak = 0
        elif scene_changed:
            hs.kind = "portal"
            hs.leads_to = cur_scene.id
            productive = True
        elif real_change >= 0.003:
            hs.kind = "hotspot"
            if real_change >= 0.012:
                productive = True
                if state.last_frame is not None:
                    for dp in reversed(_diff_targets(state.last_frame, bgr, w, h, prev_cursor, cur_cursor)):
                        _queue_diff_point(cur_scene, dp, max_requeues=1)
        else:
            hs.kind = "salient_target" if pt in prev_scene.salient_set else "dead"

        prev_scene.dry_streak = 0 if productive else (prev_scene.dry_streak + 1)

        # Online logistic bandit update (frozen on `eval` split and simulated rooms).
        feat = meta.get("feat")
        if feat is not None and not obs.get("simulated") and obs.get("split") != "eval":
            AFFORDANCE_MODEL.update(feat, 1.0 if productive else 0.0, persist=state.graph_path is not None)
        return

    if kind == "navigate" and prev_scene is not None and not scene_changed:
        pt = meta["pt"]
        hs = prev_scene.hotspots.get(pt)
        if hs is not None and hs.kind == "portal":
            hs.portal_fails += 1
            if hs.portal_fails >= 2:
                hs.kind = "hotspot"
                hs.leads_to = None
        return

    if kind == "escape" and prev_scene is not None and scene_changed:
        pt = meta["pt"]
        prev_scene.hotspots[pt] = HotspotInfo(point=pt, kind="portal", leads_to=cur_scene.id)


def _scene_item_pairs(scene: SceneNode, items: List[str], max_targets: Optional[int] = None) -> List[Tuple[str, Point]]:
    """Return untried (item_id, target_point) pairs on top spatially distinct hotspots/salient targets."""
    if not items:
        return []
    limit = max_targets if max_targets is not None else (3 if scene.is_modal else 6)
    min_sep = 140 if scene.is_modal else 110
    raw_targets = [
        h for h in scene.hotspots.values()
        if h.kind in ("hotspot", "consumed", "salient_target")
    ]
    raw_targets.sort(key=lambda h: 0 if h.kind in ("hotspot", "consumed") else 1)
    # Keep spatially distinct targets so grids of identical buttons don't stall item trials.
    targets: List[HotspotInfo] = []
    for h in raw_targets:
        if all((h.point[0] - k.point[0]) ** 2 + (h.point[1] - k.point[1]) ** 2 >= min_sep * min_sep for k in targets):
            targets.append(h)
            if len(targets) >= limit:
                break
    pairs: List[Tuple[str, Point]] = []
    for it in reversed(items):
        for h in targets:
            if it not in h.tried_items:
                pairs.append((it, h.point))
    return pairs


def _modal_is_paused(scene: SceneNode, items: List[str]) -> bool:
    return scene.is_modal and scene.paused_at_items is not None and len(items) <= scene.paused_at_items


def _has_open_frontier(scene: SceneNode, items: List[str], include_sweep: bool = False) -> bool:
    if not include_sweep and _modal_is_paused(scene, items):
        return False
    if scene.untried:
        return True
    if _scene_item_pairs(scene, items):
        return True
    return include_sweep and bool(scene.sweep_untried)


def _bfs_next_portal(state: SessionState, start_id: str, items: List[str], include_sweep: bool = False) -> Optional[Tuple[str, Point]]:
    """BFS on the learned scene graph to find the first portal toward any scene with open frontier."""
    q = deque([start_id])
    parent: Dict[str, Optional[Tuple[str, Point]]] = {start_id: None}
    while q:
        sid = q.popleft()
        node = state.scenes[sid]
        if sid != start_id and _has_open_frontier(node, items, include_sweep=include_sweep):
            cur = sid
            while parent[cur] is not None and parent[cur][0] != start_id:
                cur = parent[cur][0]
            if parent[cur] is not None:
                return cur, parent[cur][1]
            return None
        for hs in node.hotspots.values():
            if hs.kind == "portal" and hs.leads_to and hs.leads_to in state.scenes and hs.leads_to not in parent:
                parent[hs.leads_to] = (sid, hs.point)
                q.append(hs.leads_to)
    return None


def _escape_points(w: int, h: int) -> List[Point]:
    """Safe exit/back coordinates for close-ups (starts with Tricky Doors' circular Back button)."""
    norm = [
        (0.926, 0.945),  # Tricky Doors Steam bottom-right circular Back/Return button
        (0.04, 0.50),    # left edge back arrow
        (0.96, 0.50),    # right edge arrow
        (0.50, 0.85),    # lower-center fallback above inventory bar
    ]
    pts: List[Point] = []
    for u, v in norm:
        pt = (int(round(u * (w - 1))), int(round(v * (h - 1))))
        if not reserved(pt[0], pt[1], (w, h)) and not _in_inventory_bar(pt, w, h):
            pts.append(pt)
    return pts


def _pick_item_pair(state: SessionState, scene: SceneNode, bgr: np.ndarray, items: List[str]) -> Optional[Tuple[str, Point]]:
    pairs = _scene_item_pairs(scene, items)
    if not pairs:
        return None
    advisor = _get_advisor()
    if advisor is not None:
        key = (scene.id, tuple(sorted(items)))
        if key not in state.vlm_pair_cache:
            unique_targets = list(dict.fromkeys(pt for _, pt in pairs))[:10]
            try:
                state.vlm_pair_cache[key] = advisor.rank_item_targets(items, unique_targets, img=bgr)
            except Exception:
                state.vlm_pair_cache[key] = []
        for it, pt in state.vlm_pair_cache[key]:
            hs = scene.hotspots.get(pt)
            if hs is not None and it in items and it not in hs.tried_items:
                return it, pt
    return pairs[0]


def decide(obs, bgr):
    """Return the next single exploration/item/navigation action, or None when exhausted."""
    if not isinstance(obs, dict) or bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3:
        return None
    if float(bgr.std()) < 1.0:
        return None

    state = _get_session(obs)
    w, h = _size(obs, bgr)
    cur_inv = _inventory_map(obs)
    was_select = isinstance(state.last_meta, dict) and state.last_meta.get("kind") == "select_item"

    cur_scene, _ = _find_or_create_scene(state, obs, bgr, state.last_scene_id)
    _process_previous(state, obs, bgr, cur_scene, cur_inv)
    if not was_select:
        for it in cur_inv:
            if it not in state.item_order:
                state.item_order.append(it)
    active_items = [it for it in state.item_order if it in cur_inv]
    cur_scene.visits += 1

    # If a persisted scene has exhausted its old untried queue, refresh with CLAHE object peaks once.
    if not cur_scene.untried and cur_scene.visits == 1 and cur_scene.tried:
        fresh_primary, fresh_sweep, fresh_sal = _build_candidates(obs, bgr)
        cur_scene.untried = fresh_primary
        cur_scene.sweep_untried = _dedup_points(cur_scene.sweep_untried + fresh_sweep, min_dist=24.0)
        cur_scene.salient_set |= fresh_sal

    # Save snapshot & persist Knowledge Graph for multi-session continuity.
    state.last_scene_id = cur_scene.id
    state.last_frame = bgr.copy()
    if not was_select:
        state.last_inv = cur_inv
    _save_graph(state)

    # 1) Complete second half of a 2-step inventory item usage (tap target).
    if state.pending_item_use is not None:
        p_sid, item_id, target_pt = state.pending_item_use
        state.pending_item_use = None
        if p_sid == cur_scene.id:
            act = _safe_tap(obs, bgr, target_pt)
            if act is not None:
                state.last_meta = {"kind": "use_item", "scene": cur_scene.id, "item": item_id, "target": target_pt}
                return act

    # 1b) Close-up modal dry-streak budget (RL exploration budget): if a close-up modal has produced
    # no item/reveal/portal in 5 consecutive taps, pause it and return to the room to cover other objects!
    modal_budget_hit = (
        cur_scene.is_modal
        and cur_scene.parent is not None
        and (cur_scene.dry_streak >= 5 or _modal_is_paused(cur_scene, active_items))
    )
    if modal_budget_hit:
        cur_scene.paused_at_items = len(active_items)
        _save_graph(state)
        # Drop any held cursor item cleanly before exiting the modal.
        if state.held_slot_pt is not None and not obs.get("simulated"):
            drop_pt = state.held_slot_pt
            state.held_slot_pt = None
            act = _safe_tap(obs, bgr, drop_pt)
            if act is not None:
                state.last_meta = {"kind": "drop_item", "scene": cur_scene.id, "pt": drop_pt}
                return act
        # Exit via known parent portal or Tricky Doors' circular Back button.
        parent_portal = next(
            (hs.point for hs in cur_scene.hotspots.values() if hs.kind == "portal" and hs.leads_to == cur_scene.parent),
            None,
        )
        exit_pt = parent_portal or (_escape_points(w, h)[0] if _escape_points(w, h) else None)
        if exit_pt is not None:
            act = _safe_tap(obs, bgr, exit_pt)
            if act is not None:
                state.last_meta = {"kind": "escape", "scene": cur_scene.id, "pt": exit_pt}
                return act

    # 1c) If a live Tricky Doors item is still attached to the cursor, drop it back into its slot
    # before switching back to normal exploration or navigation.
    if state.held_slot_pt is not None and not obs.get("simulated"):
        next_pair = _pick_item_pair(state, cur_scene, bgr, active_items)
        if cur_scene.untried or next_pair is None:
            drop_pt = state.held_slot_pt
            state.held_slot_pt = None
            act = _safe_tap(obs, bgr, drop_pt)
            if act is not None:
                state.last_meta = {"kind": "drop_item", "scene": cur_scene.id, "pt": drop_pt}
                return act

    # 2) Explore untried candidate points in the current scene.
    dedup_r = max(22.0, 0.025 * min(w, h))
    dedup_r2 = dedup_r * dedup_r
    rgb_cache = None
    while cur_scene.untried:
        pt = cur_scene.untried.pop(0)
        is_priority = pt in cur_scene.priority_diff
        cur_scene.priority_diff.discard(pt)
        if not is_priority and any((pt[0] - t[0]) ** 2 + (pt[1] - t[1]) ** 2 <= dedup_r2 for t in cur_scene.tried):
            continue
        act = _safe_tap(obs, bgr, pt)
        if act is None:
            continue
        cur_scene.tried.append(pt)
        feat = None
        if not obs.get("simulated") and obs.get("split") != "eval":
            if rgb_cache is None:
                rgb_cache = bgr[:, :, ::-1].copy()
            feat = extract_features(rgb_cache, [pt])[0]
        state.last_meta = {"kind": "explore", "scene": cur_scene.id, "pt": pt, "feat": feat}
        _save_graph(state)
        return act

    # 3) Try untried (inventory item -> hotspot/salient target) pairs in the current scene.
    pair = _pick_item_pair(state, cur_scene, bgr, active_items)
    if pair is not None:
        item_id, target_pt = pair
        slot_pt = cur_inv.get(item_id)
        if slot_pt is not None:
            act = _safe_tap(obs, bgr, slot_pt)
            if act is not None:
                state.pre_select_inv = dict(cur_inv)
                state.held_slot_pt = slot_pt
                state.pending_item_use = (cur_scene.id, item_id, target_pt)
                state.last_meta = {"kind": "select_item", "scene": cur_scene.id, "item": item_id, "target": target_pt}
                return act

    # 4) BFS over the learned scene graph to reach another scene with Tier-1 frontier or untried items.
    nxt = _bfs_next_portal(state, cur_scene.id, active_items, include_sweep=False)
    if nxt is not None:
        target_sid, portal_pt = nxt
        act = _safe_tap(obs, bgr, portal_pt)
        if act is not None:
            state.last_meta = {"kind": "navigate", "scene": cur_scene.id, "to": target_sid, "pt": portal_pt}
            return act

    # 5) Escape / backtrack out of child close-ups that don't yet have a portal back to parent.
    has_parent_portal = any(
        hs.kind == "portal" and hs.leads_to == cur_scene.parent
        for hs in cur_scene.hotspots.values()
    )
    if cur_scene.parent is not None and not has_parent_portal:
        escapes = _escape_points(w, h)
        if cur_scene.escape_idx < len(escapes):
            pt = escapes[cur_scene.escape_idx]
            cur_scene.escape_idx += 1
            act = _safe_tap(obs, bgr, pt)
            if act is not None:
                state.last_meta = {"kind": "escape", "scene": cur_scene.id, "pt": pt}
                return act

    # 6) Exhaustive Tier-2 fallback sweep in current scene, or BFS to another scene with sweep points.
    while cur_scene.sweep_untried:
        pt = cur_scene.sweep_untried.pop(0)
        if any((pt[0] - t[0]) ** 2 + (pt[1] - t[1]) ** 2 <= dedup_r2 for t in cur_scene.tried):
            continue
        act = _safe_tap(obs, bgr, pt)
        if act is None:
            continue
        cur_scene.tried.append(pt)
        state.last_meta = {"kind": "explore", "scene": cur_scene.id, "pt": pt}
        return act

    nxt_sweep = _bfs_next_portal(state, cur_scene.id, active_items, include_sweep=True)
    if nxt_sweep is not None:
        target_sid, portal_pt = nxt_sweep
        # Unpause target scene when entering exhaustive sweep so it can finish remaining frontier.
        tgt = state.scenes.get(target_sid)
        if tgt is not None:
            tgt.paused_at_items = None
            tgt.dry_streak = 0
        act = _safe_tap(obs, bgr, portal_pt)
        if act is not None:
            state.last_meta = {"kind": "navigate", "scene": cur_scene.id, "to": target_sid, "pt": portal_pt}
            _save_graph(state)
            return act

    # 7) Final escape attempt if root/unknown scene still has untried back coordinates.
    if state.stagnant_steps < 6:
        escapes = _escape_points(w, h)
        if cur_scene.escape_idx < len(escapes):
            pt = escapes[cur_scene.escape_idx]
            cur_scene.escape_idx += 1
            act = _safe_tap(obs, bgr, pt)
            if act is not None:
                state.last_meta = {"kind": "escape", "scene": cur_scene.id, "pt": pt}
                return act

    return None
