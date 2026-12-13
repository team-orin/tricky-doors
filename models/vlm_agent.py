"""Hybrid VLM Semantic Frontier Planner + Visual Overlay + Symbolic Knowledge Graph Agent.

Architecture (BLG521E Hybrid AI):
  1. One-Shot Semantic Room Frontier Scanner (Weeks 5 & 10):
       - Upon entering any new main room, performs one dedicated semantic scan listing ALL
         distinct interactive objects (doors, drawers, cabinets, shelves, boxes, bottles,
         paintings, rugs, windows, switches) with exact 0..1000 coordinates.
       - Draws clean GREEN numbered badges [1]..[K] ONLY on UNEXPLORED semantic objects
         (never noisy floor/rug/chair-leg saliency clutter), RED 'X' on dead taps, and
         ORANGE 'P:SXX!' on exhausted portals.
       - Inside framed close-up modals, attaches a SECOND crisp zoomed crop with 50-unit
         full-screen coordinates and zero clutter.
  2. Multi-Model Gemini Chain with Automatic 429 Cooldown (stdlib urllib, zero extra deps):
       - Rotates across fast Flash/Flash-Lite pools (`gemini-3-flash-preview`,
         `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`), immediately cooling down any
         quota-exhausted model so zero latency is wasted retrying dead quotas.
  3. Symbolic Working Memory & Knowledge Graph (Week 11):
       - Tracks scene fingerprints, multi-point portal entries (large objects clickable at
         multiple pixels), verified on-screen clues, locked inventory item names, dead taps,
         dead item-uses, and per-scene exhaustion states.
  4. Automated Frontier Controller & Modal Cap (Weeks 2 & 5):
       - Fast `macro_queue` sweeps up to 3 unchecked room objects per VLM call (halting
         immediately on any scene change, item pickup, local reveal, or top narration).
       - Caps unproductive close-up tapping (`modal_dry_streak >= 4` -> auto `back`),
         self-heals cursor-stuck items on rejection text, and hard-blocks exhausted portals.
  5. Exact Solver Priority: `models.lights` and `models.puzzles` run ahead of this policy in
     `POLICIES` so grid minigames are solved optimally by GF(2)/CSP/A*/Backtracking.
"""
from __future__ import annotations

import base64
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from bridge.schema import CONFIG, reserved
from perception.screen import THUMB

Point = Tuple[int, int]
FrontierItem = Tuple[str, int, int]  # (name, nx, ny)
_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_MODEL = "gemini-3-flash-preview"
_MODEL_CHAIN: List[Tuple[str, Optional[dict]]] = [
    ("gemini-3-flash-preview", {"thinkingLevel": "low"}),
    ("gemini-3.5-flash-lite", None),
    ("gemini-3.1-flash-lite", None),
]
_MIN_CALL_INTERVAL = 2.0
_LAST_CALL_BY_MODEL: Dict[str, float] = {}
_MODEL_COOLDOWN: Dict[str, float] = {}

_FRONTIER_PROMPT = """You are scanning a "Tricky Doors" escape-room scene for the first time.
The image has a 0..1000 coordinate grid overlay (x: 0 left -> 1000 right, y: 0 top -> 1000 bottom).
IGNORE the bottom HUD (Menu icon, inventory bar, Hint lightbulb, Back button) and top-right Coins.
List EVERY distinct potentially interactive object in this room — especially:
- ALL doors (left door, right door, closet doors, gates, hatches)
- ALL drawers, dressers, wall cabinets, side tables, nightstands, ottomans
- ALL boxes, chests, safes, locks, electrical panels, switches
- ALL tables, bottles, books, shelves, paintings, frames, lamps, clocks
- ALL windows, fireplaces, aquariums, cushions/pillows, overturned chairs, rolled-up rug corners, plants

Order them by HIGHEST priority first (doors & cabinets & drawers & boxes & bottles & loose items first!).
Return ONLY valid JSON:
{"scene_name": "short room name", "objects": [{"name": "short descriptive name", "x": 0, "y": 0}]}"""

_SYSTEM_PROMPT = """You are an expert escape-room AI solving "Tricky Doors" (point-and-click adventure & puzzles).
VISUAL OVERLAY LEGEND on the screenshot (coordinates are 0..1000 for both x and y):
- Cyan/green lines: 50/100-unit coordinate ruler (x: 0 left -> 1000 right, y: 0 top -> 1000 bottom).
- RED 'X' circles: ALREADY TRIED dead spots in this scene -> DO NOT click near any RED 'X'!
- ORANGE badges 'P:SXX!': EXHAUSTED close-up portals -> DO NOT re-enter until you get a NEW item or clue!
- CYAN badges 'P:SXX': Open portals to other scenes -> click here to revisit when you have a matching tool or want to enter another room!
- GREEN numbered circles [1]..[K]: UNEXPLORED SEMANTIC OBJECTS in this room (doors, drawers, cabinets, boxes, bottles, shelves, etc.)!
- Bottom-center brown bar: INVENTORY slots S0..S6. Bottom-right blue arrow: BACK (x=926, y=945).
- NEVER click Menu (x=50..155, y=865..1000), Coins (x=880..1000, y=0..120), or Hint lightbulb (x=780..895, y=865..1000).
- If a SECOND zoomed image is attached, it is a crisp close-up zoom of the modal WITH THE SAME full-screen 0..1000 coordinates!

WINNING STRATEGY RULES:
1. READ TOP WHITE NARRATION TEXT FIRST (e.g. "The room is dark.", "Locked", "The hand will not fit...", "The coals form a pile..."). Act immediately on what it means!
2. SYSTEMATIC ROOM EXPLORATION (CRITICAL!): In any main room, work through the UNEXPLORED ROOM OBJECTS (GREEN [1]..[K] — doors, cabinets, drawers, bottles, shelves, boxes, etc.) systematically!
   - When tapping to explore a room (action_type="tap"), ALSO return "backup_taps": [[x2,y2], [x3,y3]] with 2 OTHER unexplored GREEN [k] objects! Our fast controller tries them sequentially and STOPS IMMEDIATELY the instant any tap opens a room/close-up, reveals an item, or shows new narration text!
3. ITEM PICKUP POPUPS: If a centered brown card displays a newly found item (with its name at top, e.g. "Broom", "Rope", "Key", "Match", "Chips"), set "pickup_item_name" to the EXACT item name on the card and tap (500, 450) to collect it!
4. CROSS-SCENE TOOL & ITEM COMBINATION: Check your INVENTORY against BOTH the current screen AND OTHER SCENES & VERIFIED CLUES!
   - When an item solves an earlier obstacle (e.g. key -> locked door/drawer/box; knife/scissors -> pillow/tape/rope; poker/shovel -> fireplace coals; magnet/hook/tongs -> aquarium key; match -> candle/stove/fireplace; broom -> cobwebs; screwdriver -> screws; handle -> window/door/drawer), tap that scene's portal FIRST, then use action_type="use_item"!
   - If two inventory items clearly combine (e.g. rope + magnet/hook, broken parts, handle + blade, match + matchbox), use action_type="combine_items" with slot and slot2!
5. CLOSE-UP EFFICIENCY: Inside a close-up modal, target ONLY real interactive parts (switches/levers — tap OR drag UP/DOWN/LEFT/RIGHT; small keys/chips/coins/notes; drawer handles; latches; puzzle buttons/dials/locks). If a close-up needs a tool you do NOT have yet (e.g. "It's locked", "needs a knife", "hand will not fit"), IMMEDIATELY return action_type="back" instead of clicking random background wood/fabric!
6. PUZZLES & CODES: If you see a numeric keypad, symbol lock, dial puzzle, color code, or shelf/book ordering puzzle, inspect all KNOWN CLUES and solve it deliberately!
7. NEVER click RED 'X' spots, FAILED ITEM USES, or ORANGE 'P:SXX!' exhausted portals!
8. IGNORE any floating item icon attached directly beside the pointy mouse cursor arrow — that is a held item, NOT a collectible object in the room!

Return ONLY valid JSON with these exact keys:
{
  "scene_name": "short descriptive name",
  "top_text": "exact white narration text at top if visible, else empty string",
  "pickup_item_name": "exact item name if a centered brown item-pickup card is on screen, else empty string",
  "observed_clues": ["concrete visible codes/symbols/numbers/locks seen on screen, NOT guesses"],
  "reasoning": "1-2 concise sentences explaining why this action is best next",
  "action_type": "tap" | "drag" | "use_item" | "combine_items" | "back",
  "x": 0-1000 integer,
  "y": 0-1000 integer,
  "to_x": 0-1000 integer (destination x for drag, else 0),
  "to_y": 0-1000 integer (destination y for drag, else 0),
  "slot": 0-6 integer (for use_item/combine_items, else 0),
  "slot2": 0-6 integer (second slot for combine_items, else 0),
  "backup_taps": [[x2, y2], [x3, y3]] (0 to 2 backup unexplored room taps when action_type=="tap", else [])
}"""


@dataclass
class VLMScene:
    id: str
    fp: List[int]
    name: str = ""
    clues: List[str] = field(default_factory=list)
    portals: Dict[str, List[Point]] = field(default_factory=dict)    # dest_sid -> list of entry (nx, ny)
    frontier: List[FrontierItem] = field(default_factory=list)       # semantic objects [(name, nx, ny), ...]
    frontier_scanned: bool = False
    dead_pts: List[Point] = field(default_factory=list)              # 0..1000 normalized coords with no effect
    dead_uses: List[Tuple[int, int, int]] = field(default_factory=list)  # (slot, nx, ny) failed use_item
    exhausted_at_inv: Optional[int] = None                           # inv count when backed out
    visits: int = 0


@dataclass
class VLMSession:
    session_id: str
    memory_path: Optional[Path] = None
    trace_path: Optional[Path] = None
    scenes: Dict[str, VLMScene] = field(default_factory=dict)
    clues: List[str] = field(default_factory=list)
    inv_names: Dict[int, str] = field(default_factory=dict)
    pending_pickup_name: str = ""
    history: List[dict] = field(default_factory=list)
    last_scene_id: Optional[str] = None
    last_inv_count: int = 0
    confirmed_inv_count: int = 0
    last_inv_map: Dict[int, Point] = field(default_factory=dict)
    last_meta: Optional[dict] = None
    pending_step2: Optional[dict] = None
    macro_queue: List[dict] = field(default_factory=list)
    prev_bgr: Optional[np.ndarray] = None
    pre_use_bgr: Optional[np.ndarray] = None
    last_use_scene: Optional[str] = None
    last_use_slot: Optional[int] = None
    held_slot_pt: Optional[Point] = None
    held_slot_idx: Optional[int] = None
    just_backed_from: Optional[str] = None
    modal_dry_streak: int = 0
    new_item_alert: bool = False
    item_consumed_alert: bool = False
    consecutive_errors: int = 0


_SESSION: Optional[VLMSession] = None
_DOTENV_CACHE: Optional[Dict[str, str]] = None


def reset_state() -> None:
    """Clear in-memory session state (useful in tests)."""
    global _SESSION
    _SESSION = None


def _parse_env_file(path: Path, env_map: Dict[str, str]) -> None:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except Exception:
        return
    non_empty = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    found_kv = False
    for line in non_empty:
        if "=" in line:
            found_kv = True
            k, v = line.split("=", 1)
            k = k.strip().upper()
            v = v.strip().strip('"').strip("'")
            if k and v:
                env_map[k] = v
    if not found_kv and len(non_empty) == 1 and "gemini" in path.stem.lower():
        env_map["GEMINI_API_KEY"] = non_empty[0].strip().strip('"').strip("'")


def _read_dotenv() -> Dict[str, str]:
    global _DOTENV_CACHE
    if _DOTENV_CACHE is not None:
        return _DOTENV_CACHE
    env_map: Dict[str, str] = {}
    env_path = _ROOT / ".env"
    if env_path.is_file():
        _parse_env_file(env_path, env_map)
    elif env_path.is_dir():
        for child in sorted(env_path.iterdir()):
            if child.is_file():
                _parse_env_file(child, env_map)
    _DOTENV_CACHE = env_map
    return env_map


def _get_config(name: str, default: str = "") -> str:
    val = os.getenv(name)
    if val is not None and val.strip():
        return val.strip()
    return _read_dotenv().get(name.upper(), default).strip()


def get_api_key() -> Optional[str]:
    """Return configured Gemini API key (env or .env), or None if VLM disabled/unconfigured."""
    if _get_config("TRICKY_VLM", "").lower() in ("0", "false", "no", "off"):
        return None
    for key_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = _get_config(key_name)
        if val:
            return val
    return None


def _memory_paths(obs: dict) -> Tuple[Optional[Path], Optional[Path]]:
    if obs.get("simulated") or _get_config("TRICKY_NO_PERSIST", "").lower() in ("1", "true", "yes"):
        return None, None
    ep = obs.get("episode")
    if ep is None:
        return None, None
    split = str(obs.get("split") or "probe")
    tag = _get_config("TRICKY_MEMORY_TAG", "").strip()
    suffix = f"_{tag}" if tag else ""
    base = _ROOT / "data" / "live" / "graphs"
    return (
        base / f"ep{int(ep):02d}_{split}{suffix}_vlm_memory.json",
        base / f"ep{int(ep):02d}_{split}{suffix}_vlm_trace.jsonl",
    )


def _save_memory(st: VLMSession) -> None:
    if st.memory_path is None:
        return
    try:
        st.memory_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "clues": st.clues[-30:],
            "inv_names": {str(k): v for k, v in st.inv_names.items()},
            "history": st.history[-25:],
            "held_slot_idx": st.held_slot_idx,
            "scenes": {
                sid: {
                    "id": s.id,
                    "fp": s.fp,
                    "name": s.name,
                    "clues": s.clues[-10:],
                    "portals": {dst: [list(p) for p in pts[-6:]] for dst, pts in s.portals.items()},
                    "frontier": [[nm, x, y] for nm, x, y in s.frontier[:25]],
                    "frontier_scanned": s.frontier_scanned,
                    "dead_pts": [list(p) for p in s.dead_pts[-60:]],
                    "dead_uses": [list(u) for u in s.dead_uses[-60:]],
                    "exhausted_at_inv": s.exhausted_at_inv,
                    "visits": s.visits,
                }
                for sid, s in st.scenes.items()
            },
        }
        st.memory_path.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


def _load_memory(st: VLMSession) -> None:
    if st.memory_path is None or not st.memory_path.is_file():
        return
    try:
        data = json.loads(st.memory_path.read_text(encoding="utf-8"))
        dedup_clues: List[str] = []
        for c in (data.get("clues") or []):
            cs = str(c).strip()
            if cs and cs not in dedup_clues:
                dedup_clues.append(cs)
        st.clues = dedup_clues[-30:]
        st.inv_names = {int(k): str(v) for k, v in (data.get("inv_names") or {}).items() if str(v).strip()}
        st.history = list(data.get("history") or [])[-25:]
        hidx = data.get("held_slot_idx")
        st.held_slot_idx = int(hidx) if hidx is not None else None
        for sid, raw in (data.get("scenes") or {}).items():
            portals: Dict[str, List[Point]] = {}
            for dst, pt_val in (raw.get("portals") or {}).items():
                if isinstance(pt_val, list) and pt_val:
                    if isinstance(pt_val[0], (int, float)) and len(pt_val) == 2:
                        portals[str(dst)] = [(int(pt_val[0]), int(pt_val[1]))]
                    else:
                        portals[str(dst)] = [
                            (int(p[0]), int(p[1])) for p in pt_val
                            if isinstance(p, (list, tuple)) and len(p) == 2
                        ]
            frontier: List[FrontierItem] = [
                (str(f[0]), int(f[1]), int(f[2]))
                for f in (raw.get("frontier") or [])
                if isinstance(f, (list, tuple)) and len(f) == 3
            ]
            dead_uses = [
                (int(u[0]), int(u[1]), int(u[2]))
                for u in (raw.get("dead_uses") or [])
                if isinstance(u, (list, tuple)) and len(u) == 3
            ]
            ex = raw.get("exhausted_at_inv")
            st.scenes[sid] = VLMScene(
                id=str(raw.get("id", sid)),
                fp=[int(v) for v in raw.get("fp", [])],
                name=str(raw.get("name", "")),
                clues=[str(c) for c in (raw.get("clues") or [])][-10:],
                portals=portals,
                frontier=frontier,
                frontier_scanned=bool(raw.get("frontier_scanned", False)),
                dead_pts=[(int(p[0]), int(p[1])) for p in (raw.get("dead_pts") or [])],
                dead_uses=dead_uses,
                exhausted_at_inv=int(ex) if ex is not None else None,
                visits=int(raw.get("visits", 0)),
            )
        for c in st.clues:
            m = re.match(r"^\[(S\d+)\]\s+(.+)$", c)
            if m and m.group(1) in st.scenes:
                sc = st.scenes[m.group(1)]
                if m.group(2) not in sc.clues:
                    sc.clues.append(m.group(2))
    except Exception:
        st.scenes.clear()


def _append_trace(st: VLMSession, record: dict) -> None:
    if st.trace_path is None:
        return
    try:
        st.trace_path.parent.mkdir(parents=True, exist_ok=True)
        with st.trace_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _get_session(obs: dict) -> VLMSession:
    global _SESSION
    obs_id = obs.get("id", "")
    sid = obs_id.split("/")[0] if "/" in obs_id else obs_id
    if _SESSION is None or _SESSION.session_id != sid:
        mpath, tpath = _memory_paths(obs)
        _SESSION = VLMSession(session_id=sid, memory_path=mpath, trace_path=tpath)
        _load_memory(_SESSION)
    return _SESSION


def _size(obs: dict, bgr: np.ndarray) -> Tuple[int, int]:
    sz = obs.get("size")
    if isinstance(sz, (list, tuple)) and len(sz) == 2:
        return int(sz[0]), int(sz[1])
    return int(bgr.shape[1]), int(bgr.shape[0])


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


def _scenes_match(f1: List[int], f2: List[int]) -> Tuple[bool, float]:
    if len(f1) != len(f2) or not f1:
        return False, 1.0
    a = np.asarray(f1, dtype=np.float32)
    b = np.asarray(f2, dtype=np.float32)
    diff = np.abs(a - b)
    mean_d = float(diff.mean() / 255.0)
    changed_frac = float((diff > 24.0).mean())
    return (mean_d <= 0.028 and changed_frac <= 0.14), mean_d


def _find_or_create_scene(st: VLMSession, obs: dict, bgr: np.ndarray) -> Tuple[VLMScene, bool]:
    fp = _fingerprint(obs, bgr)
    best, best_d = None, 1e9
    for sc in st.scenes.values():
        matched, d = _scenes_match(sc.fp, fp)
        if matched and d < best_d:
            best, best_d = sc, d
    if best is not None:
        return best, False
    sid = f"S{len(st.scenes):02d}"
    sc = VLMScene(id=sid, fp=fp)
    st.scenes[sid] = sc
    return sc, True


def _slot_centers(obs: dict, w: int, h: int) -> Dict[int, Point]:
    bx, by, bw, bh = CONFIG["inventory_bar"]
    slots = int(CONFIG["inventory_slots"])
    x0 = round(bx * w / 1600)
    y0 = round(by * h / 900)
    bw_s = round(bw * w / 1600)
    bh_s = round(bh * h / 900)
    sw = bw_s // slots
    centers: Dict[int, Point] = {
        i: (int(x0 + i * sw + sw // 2), int(y0 + bh_s // 2))
        for i in range(slots)
    }
    for entry in obs.get("inventory") or []:
        if isinstance(entry, dict) and "slot" in entry and "xy" in entry:
            xy = entry["xy"]
            if isinstance(xy, (list, tuple)) and len(xy) == 2:
                centers[int(entry["slot"])] = (int(xy[0]), int(xy[1]))
    return centers


def _in_forbidden_hud(x: int, y: int, w: int, h: int) -> bool:
    if reserved(x, y, (w, h)):
        return True
    u = x / max(w - 1, 1)
    v = y / max(h - 1, 1)
    if 0.05 <= u <= 0.155 and v >= 0.865:
        return True
    return False


def _norm_to_px(nx: int, ny: int, w: int, h: int) -> Point:
    px = int(np.clip(round(nx * (w - 1) / 1000.0), 0, w - 1))
    py = int(np.clip(round(ny * (h - 1) / 1000.0), 0, h - 1))
    return px, py


def _detect_closeup_box(bgr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Detect Tricky Doors' framed close-up modal (bright bordered box over dimmed background)."""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    roi = gray[int(0.06 * h):int(0.84 * h), :]
    edges = cv2.Canny(roi, 70, 180)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    bg_l = gray[int(0.15 * h):int(0.75 * h), :int(0.08 * w)]
    bg_r = gray[int(0.15 * h):int(0.75 * h), int(0.92 * w):]
    bg_mean = float(0.5 * (bg_l.mean() + bg_r.mean()))

    best = None
    best_score = -1.0
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        if not (0.20 * w <= bw <= 0.78 * w and 0.25 * h <= bh <= 0.76 * h):
            continue
        y_full = y + int(0.06 * h)
        cx = x + bw / 2.0
        if abs(cx - w / 2.0) > 0.14 * w:
            continue
        inner = gray[y_full + 10:y_full + bh - 10, x + 10:x + bw - 10]
        if inner.size == 0:
            continue
        inner_mean = float(inner.mean())
        if inner_mean < bg_mean + 14.0:
            continue
        score = inner_mean - bg_mean + 0.0001 * (bw * bh)
        if score > best_score:
            best_score = score
            best = (int(x), int(y_full), int(bw), int(bh))
    return best


def _has_top_narration(bgr: np.ndarray) -> bool:
    h, w = bgr.shape[:2]
    strip = bgr[:int(0.082 * h), int(0.14 * w):int(0.84 * w)]
    if strip.size == 0:
        return False
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    return float((gray > 205).mean()) >= 0.008


def _is_portal_exhausted(st: VLMSession, dst: Optional[VLMScene]) -> bool:
    if dst is None or dst.exhausted_at_inv is None:
        return False
    return (
        dst.exhausted_at_inv == st.confirmed_inv_count
        and (st.confirmed_inv_count == 0 or len(dst.dead_uses) > 0 or dst.visits >= 2)
    )


def _all_portal_points(cur_scene: VLMScene) -> List[Point]:
    pts: List[Point] = []
    for plist in cur_scene.portals.values():
        pts.extend(plist)
    return pts


def _record_portal(prev_scene: VLMScene, dst_id: str, npt: Point) -> None:
    plist = prev_scene.portals.setdefault(dst_id, [])
    if all(abs(npt[0] - p[0]) > 25 or abs(npt[1] - p[1]) > 25 for p in plist):
        plist.append(npt)


def _propose_fallback_markers(
    bgr: np.ndarray,
    cur_scene: VLMScene,
    w: int,
    h: int,
    max_markers: int = 8,
    cursor_xy: Optional[List[int]] = None,
) -> List[FrontierItem]:
    """Sparse unexplored room anchors used only if semantic frontier is empty or simulated."""
    portal_pts = _all_portal_points(cur_scene)
    chosen: List[FrontierItem] = []
    for gx in (55, 160, 290, 440, 580, 730, 860):
        for gy in (180, 320, 480, 650):
            px, py = _norm_to_px(gx, gy, w, h)
            if _in_forbidden_hud(px, py, w, h):
                continue
            if cursor_xy and len(cursor_xy) == 2:
                if -25 <= (px - cursor_xy[0]) <= 110 and -25 <= (py - cursor_xy[1]) <= 110:
                    continue
            if any(abs(gx - dx) <= 45 and abs(gy - dy) <= 45 for dx, dy in cur_scene.dead_pts):
                continue
            if any(abs(gx - ptx) <= 65 and abs(gy - pty) <= 65 for ptx, pty in portal_pts):
                continue
            chosen.append((f"area({gx},{gy})", gx, gy))
            if len(chosen) >= max_markers:
                return chosen
    return chosen


def _remaining_frontier(
    st: VLMSession,
    cur_scene: VLMScene,
    bgr: np.ndarray,
    is_modal: bool,
    w: int,
    h: int,
    cursor_xy: Optional[List[int]] = None,
) -> List[FrontierItem]:
    """Filter scene's semantic object checklist to ONLY truly unexplored objects."""
    if is_modal:
        return []
    portal_pts = _all_portal_points(cur_scene)
    out: List[FrontierItem] = []
    for nm, nx, ny in cur_scene.frontier:
        px, py = _norm_to_px(nx, ny, w, h)
        if _in_forbidden_hud(px, py, w, h):
            continue
        if any(abs(nx - dx) <= 35 and abs(ny - dy) <= 35 for dx, dy in cur_scene.dead_pts):
            continue
        if any(abs(nx - ptx) <= 55 and abs(ny - pty) <= 55 for ptx, pty in portal_pts):
            continue
        out.append((nm, nx, ny))
    if not out:
        return _propose_fallback_markers(bgr, cur_scene, w, h, max_markers=8, cursor_xy=cursor_xy)
    return out[:12]


def _annotate_frame(
    st: VLMSession,
    bgr: np.ndarray,
    cur_scene: VLMScene,
    frontier: List[FrontierItem],
) -> np.ndarray:
    """Draw 50/100 coordinate ruler, S0..S6 slots, RED X dead taps, portal badges, and GREEN semantic [k]."""
    h, w = bgr.shape[:2]
    target_w = min(1024, w)
    scale = target_w / max(w, 1)
    nh = max(120, int(round(h * scale)))
    vis = cv2.resize(bgr, (target_w, nh), interpolation=cv2.INTER_AREA)

    ov = vis.copy()
    for step in range(50, 1000, 100):
        gx = int(round(step * target_w / 1000.0))
        gy = int(round(step * nh / 1000.0))
        cv2.line(ov, (gx, 0), (gx, nh - 1), (180, 220, 180), 1)
        cv2.line(ov, (0, gy), (target_w - 1, gy), (180, 220, 180), 1)
    vis = cv2.addWeighted(ov, 0.12, vis, 0.88, 0)

    ov2 = vis.copy()
    for step in range(100, 1000, 100):
        gx = int(round(step * target_w / 1000.0))
        gy = int(round(step * nh / 1000.0))
        cv2.line(ov2, (gx, 0), (gx, nh - 1), (0, 255, 255), 1)
        cv2.line(ov2, (0, gy), (target_w - 1, gy), (0, 255, 255), 1)
    vis = cv2.addWeighted(ov2, 0.24, vis, 0.76, 0)

    for step in range(100, 1000, 100):
        gx = int(round(step * target_w / 1000.0))
        gy = int(round(step * nh / 1000.0))
        cv2.putText(vis, str(step), (gx + 2, nh - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 0), 2)
        cv2.putText(vis, str(step), (gx + 2, nh - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1)
        cv2.putText(vis, str(step), (4, gy - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 0), 2)
        cv2.putText(vis, str(step), (4, gy - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1)

    for dx, dy in cur_scene.dead_pts[-35:]:
        px = int(round(dx * target_w / 1000.0))
        py = int(round(dy * nh / 1000.0))
        cv2.circle(vis, (px, py), 8, (0, 0, 180), 1)
        cv2.line(vis, (px - 5, py - 5), (px + 5, py + 5), (40, 40, 255), 2)
        cv2.line(vis, (px - 5, py + 5), (px + 5, py - 5), (40, 40, 255), 2)

    for dst_id, plist in cur_scene.portals.items():
        if not plist:
            continue
        px_n, py_n = plist[0]
        dst = st.scenes.get(dst_id)
        exhausted = _is_portal_exhausted(st, dst)
        px = int(round(px_n * target_w / 1000.0))
        py = int(round(py_n * nh / 1000.0))
        color = (0, 140, 255) if exhausted else (255, 220, 40)
        tag = f"P:{dst_id}!" if exhausted else f"P:{dst_id}"
        cv2.rectangle(vis, (px - 26, py - 10), (px + 28, py + 10), (0, 0, 0), -1)
        cv2.rectangle(vis, (px - 26, py - 10), (px + 28, py + 10), color, 2)
        cv2.putText(vis, tag, (px - 23, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)

    for idx, (_, mx_n, my_n) in enumerate(frontier, 1):
        px = int(round(mx_n * target_w / 1000.0))
        py = int(round(my_n * nh / 1000.0))
        cv2.circle(vis, (px, py), 10, (0, 0, 0), -1)
        cv2.circle(vis, (px, py), 10, (60, 255, 90), 2)
        lbl = str(idx)
        ox = -4 if len(lbl) == 1 else -8
        cv2.putText(vis, lbl, (px + ox, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (120, 255, 140), 1)

    bx, by, bw, bh = CONFIG["inventory_bar"]
    slots = int(CONFIG["inventory_slots"])
    x0 = round(bx * target_w / 1600)
    y0 = round(by * nh / 900)
    sw = round(bw * target_w / 1600) // slots
    for i in range(slots):
        lx = x0 + i * sw + 4
        ly = max(14, y0 + 14)
        cv2.putText(vis, f"S{i}", (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2)
        cv2.putText(vis, f"S{i}", (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 255, 120), 1)

    return vis


def _annotate_closeup_zoom(
    bgr: np.ndarray,
    modal_box: Tuple[int, int, int, int],
    cur_scene: VLMScene,
) -> Optional[np.ndarray]:
    """Create an uncluttered zoomed 768px crop of the close-up modal with full-screen 0..1000 ruler."""
    h, w = bgr.shape[:2]
    mx, my, mw, mh = modal_box
    pad_x, pad_y = int(0.03 * mw), int(0.03 * mh)
    x0, y0 = max(0, mx - pad_x), max(0, my - pad_y)
    x1, y1 = min(w, mx + mw + pad_x), min(h, my + mh + pad_y)
    crop = bgr[y0:y1, x0:x1]
    if crop.size == 0 or crop.shape[1] < 60 or crop.shape[0] < 60:
        return None
    target_w = 768
    scale = target_w / crop.shape[1]
    nh = max(100, int(round(crop.shape[0] * scale)))
    vis = cv2.resize(crop, (target_w, nh), interpolation=cv2.INTER_CUBIC)

    ov = vis.copy()
    for step in range(50, 1000, 50):
        px_full = step * (w - 1) / 1000.0
        py_full = step * (h - 1) / 1000.0
        if x0 <= px_full <= x1:
            gx = int(round((px_full - x0) * scale))
            col = (0, 255, 255) if step % 100 == 0 else (170, 220, 170)
            cv2.line(ov, (gx, 0), (gx, nh - 1), col, 1)
            cv2.putText(vis, str(step), (gx + 2, nh - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 0), 2)
            cv2.putText(vis, str(step), (gx + 2, nh - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1)
        if y0 <= py_full <= y1:
            gy = int(round((py_full - y0) * scale))
            col = (0, 255, 255) if step % 100 == 0 else (170, 220, 170)
            cv2.line(ov, (0, gy), (target_w - 1, gy), col, 1)
            cv2.putText(vis, str(step), (3, gy - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 0), 2)
            cv2.putText(vis, str(step), (3, gy - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1)
    vis = cv2.addWeighted(ov, 0.22, vis, 0.78, 0)

    for dx, dy in cur_scene.dead_pts[-25:]:
        px_full = dx * (w - 1) / 1000.0
        py_full = dy * (h - 1) / 1000.0
        if x0 <= px_full <= x1 and y0 <= py_full <= y1:
            px = int(round((px_full - x0) * scale))
            py = int(round((py_full - y0) * scale))
            cv2.line(vis, (px - 6, py - 6), (px + 6, py + 6), (40, 40, 255), 2)
            cv2.line(vis, (px - 6, py + 6), (px + 6, py - 6), (40, 40, 255), 2)

    return vis


def _build_user_prompt(
    st: VLMSession,
    obs: dict,
    cur_scene: VLMScene,
    frontier: List[FrontierItem],
    is_modal: bool,
    extra_warning: str = "",
) -> str:
    inv_slots = [int(e["slot"]) for e in (obs.get("inventory") or []) if isinstance(e, dict) and "slot" in e]
    inv_desc = [f"S{sl}={st.inv_names.get(sl, 'inspect visually in bar')}" for sl in inv_slots]
    inv_str = ", ".join(inv_desc) or "empty"

    scene_list = [f"{s.id}({s.name or '?'}, visits={s.visits})" for s in list(st.scenes.values())[-14:]]

    portal_lines = []
    for dst_id, plist in cur_scene.portals.items():
        if not plist:
            continue
        px, py = plist[0]
        dst = st.scenes.get(dst_id)
        dname = dst.name if dst and dst.name else "?"
        status = "EXHAUSTED — DO NOT RE-ENTER YET" if _is_portal_exhausted(st, dst) else "open"
        dclues = f" | clues: {'; '.join(dst.clues[-3:])}" if (dst and dst.clues) else ""
        portal_lines.append(f"- tap ({px},{py}) -> {dst_id} ({dname}) [{status}]{dclues}")
    portal_str = "\n".join(portal_lines) or "none recorded yet"

    other_clue_lines = []
    for s in st.scenes.values():
        if s.id == cur_scene.id or not s.clues:
            continue
        other_clue_lines.append(f"- {s.id} ({s.name or '?'}): {'; '.join(s.clues[-3:])}")
    other_clues_str = "\n".join(other_clue_lines[-8:]) or "none"

    frontier_str = ", ".join(f"[{i}] {nm} ({x},{y})" for i, (nm, x, y) in enumerate(frontier, 1)) or "none"
    dead_str = ", ".join(f"({x},{y})" for x, y in cur_scene.dead_pts[-20:]) or "none"
    dead_use_str = ", ".join(f"S{sl}@({x},{y})" for sl, x, y in cur_scene.dead_uses[-20:]) or "none"
    clues_str = "; ".join(st.clues[-12:]) or "none yet"
    hist_lines = [f"- [{h.get('scene')}] {h.get('summary')} -> {h.get('outcome')}" for h in st.history[-10:]]
    hist_str = "\n".join(hist_lines) or "none (first turn)"

    view_type = "FRAMED CLOSE-UP MODAL (zoomed image #2 attached)" if is_modal else "MAIN ROOM VIEW"
    prompt = (
        f"CURRENT SCENE: {cur_scene.id} ({cur_scene.name or 'new'}) | {view_type} | visits={cur_scene.visits}\n"
        f"DISCOVERED SCENES: {', '.join(scene_list)}\n"
        f"INVENTORY: {inv_str}\n"
        f"UNEXPLORED ROOM OBJECTS (GREEN [k]): {frontier_str}\n"
        f"KNOWN PORTALS FROM {cur_scene.id}:\n{portal_str}\n"
        f"OTHER SCENES & VERIFIED CLUES:\n{other_clues_str}\n"
        f"GLOBAL VERIFIED CLUES: {clues_str}\n"
        f"RECENT ACTIONS & OUTCOMES:\n{hist_str}\n"
        f"RED 'X' DEAD TAPS IN {cur_scene.id} (DO NOT REPEAT): {dead_str}\n"
        f"FAILED ITEM USES IN {cur_scene.id} (DO NOT REPEAT): {dead_use_str}\n"
    )
    if st.item_consumed_alert:
        prompt += (
            "STRATEGY HINT: Your inventory item was JUST CONSUMED! Immediately interact with what was revealed/unlocked!\n"
        )
    elif st.new_item_alert and inv_slots:
        prompt += (
            "STRATEGY HINT: You just acquired a NEW item! Check KNOWN PORTALS & OTHER SCENES' CLUES "
            "to see if an earlier close-up/door/lock needs this item, OR continue exploring UNEXPLORED ROOM OBJECTS!\n"
        )
    elif not is_modal and frontier:
        prompt += (
            "STRATEGY HINT: Pick an UNEXPLORED ROOM OBJECT from GREEN [1]..[K] (doors, drawers, cabinets, bottles, shelves, boxes) "
            "and put 2 MORE unchecked GREEN objects in backup_taps so we sweep the whole room fast!\n"
        )
    if extra_warning:
        prompt += f"IMPORTANT CORRECTION: {extra_warning}\n"
    prompt += "Read the top white text carefully and return the best next JSON action."
    return prompt


def _gemini_request(
    api_key: str,
    model: str,
    thinking_cfg: Optional[dict],
    images_b64: List[str],
    prompt: str,
    system_prompt: Optional[str] = _SYSTEM_PROMPT,
    max_tokens: int = 650,
    timeout: float = 20.0,
) -> dict:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )
    parts: List[dict] = [{"text": prompt}]
    for b64 in images_b64:
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64}})

    gen_cfg: dict = {
        "temperature": 0.1,
        "responseMimeType": "application/json",
        "maxOutputTokens": max_tokens,
    }
    if thinking_cfg:
        gen_cfg["thinkingConfig"] = thinking_cfg

    body: dict = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": gen_cfg,
    }
    if system_prompt:
        body["system_instruction"] = {"parts": [{"text": system_prompt}]}

    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    last_ts = _LAST_CALL_BY_MODEL.get(model, 0.0)
    wait = _MIN_CALL_INTERVAL - (time.monotonic() - last_ts)
    if wait > 0:
        time.sleep(wait)
    _LAST_CALL_BY_MODEL[model] = time.monotonic()

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    candidates = raw.get("candidates") or []
    if not candidates:
        raise RuntimeError("Empty Gemini candidates")
    resp_parts = candidates[0].get("content", {}).get("parts") or []
    text = "".join(str(p.get("text", "")) for p in resp_parts if not p.get("thought")).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S).strip()
    return json.loads(text)


def _active_model_chain(primary: str) -> List[Tuple[str, Optional[dict]]]:
    now = time.monotonic()
    ordered: List[Tuple[str, Optional[dict]]] = []
    primary_tc = next((tc for m, tc in _MODEL_CHAIN if m == primary), None)
    ordered.append((primary, primary_tc))
    for m, tc in _MODEL_CHAIN:
        if m != primary:
            ordered.append((m, tc))
    ready = [(m, tc) for m, tc in ordered if _MODEL_COOLDOWN.get(m, 0.0) <= now]
    return ready if ready else ordered


def _call_gemini(
    api_key: str,
    model: str,
    jpeg_b64: str,
    prompt: str,
    extra_images: Optional[List[str]] = None,
    system_prompt: Optional[str] = _SYSTEM_PROMPT,
    max_tokens: int = 650,
    timeout: float = 20.0,
) -> dict:
    """Call Gemini with smart 429 cooldown and instant failover across Flash/Flash-Lite pools."""
    images = [jpeg_b64] + list(extra_images or [])
    last_err: Optional[Exception] = None
    for m_name, tc in _active_model_chain(model):
        for attempt in range(2):
            try:
                return _gemini_request(
                    api_key, m_name, tc, images, prompt,
                    system_prompt=system_prompt, max_tokens=max_tokens, timeout=timeout,
                )
            except urllib.error.HTTPError as e:
                last_err = e
                if e.code == 429:
                    # Cool down quota-exhausted model for 10 min and fail over immediately!
                    _MODEL_COOLDOWN[m_name] = time.monotonic() + 600.0
                    break
                if e.code in (500, 502, 503, 504):
                    if attempt == 0:
                        time.sleep(1.2)
                        continue
                    _MODEL_COOLDOWN[m_name] = time.monotonic() + 45.0
                    break
                raise
            except Exception as e:
                last_err = e
                if attempt == 0:
                    time.sleep(0.8)
                    continue
                break
    raise RuntimeError(f"All Gemini models failed: {last_err}")


def _scan_room_frontier(
    api_key: str,
    model: str,
    st: VLMSession,
    cur_scene: VLMScene,
    bgr: np.ndarray,
    w: int,
    h: int,
) -> None:
    """One-shot semantic scan extracting all distinct doors/drawers/cabinets/items in a new main room."""
    cur_scene.frontier_scanned = True
    clean_vis = _annotate_frame(st, bgr, cur_scene, [])
    ok, buf = cv2.imencode(".jpg", clean_vis, [cv2.IMWRITE_JPEG_QUALITY, 78])
    if not ok:
        return
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    try:
        res = _call_gemini(
            api_key, model, b64, _FRONTIER_PROMPT,
            system_prompt=None, max_tokens=900, timeout=18.0,
        )
    except Exception as exc:
        print(f"[VLM-SCAN {cur_scene.id}] scan skipped: {exc}", file=sys.stderr, flush=True)
        return

    if isinstance(res, list):
        objs = res
        sname = ""
    elif isinstance(res, dict):
        objs = res.get("objects") or []
        sname = str(res.get("scene_name", "")).strip()
    else:
        return

    if sname and not cur_scene.name:
        cur_scene.name = sname

    items: List[FrontierItem] = []
    for o in objs:
        if not isinstance(o, dict):
            continue
        try:
            nm = str(o.get("name", "object")).strip()[:28]
            nx, ny = int(o.get("x", -1)), int(o.get("y", -1))
        except (TypeError, ValueError):
            continue
        if not (10 <= nx <= 990 and 85 <= ny <= 845):
            continue
        px, py = _norm_to_px(nx, ny, w, h)
        if _in_forbidden_hud(px, py, w, h):
            continue
        if any(abs(nx - ex) <= 35 and abs(ny - ey) <= 35 for _, ex, ey in items):
            continue
        items.append((nm, nx, ny))
        if len(items) >= 20:
            break

    cur_scene.frontier = items
    print(
        f"[VLM-SCAN {cur_scene.id}:{cur_scene.name}] mapped {len(items)} semantic objects: "
        + ", ".join(f"{nm}({x},{y})" for nm, x, y in items[:8]),
        file=sys.stderr,
        flush=True,
    )
    _save_memory(st)


def _local_roi_diff(before: Optional[np.ndarray], after: np.ndarray, xy: Optional[List[int]]) -> float:
    if before is None or xy is None or len(xy) != 2 or before.shape != after.shape:
        return 0.0
    h, w = after.shape[:2]
    tx, ty = int(xy[0]), int(xy[1])
    x0, x1 = max(0, tx - 150), min(w, tx + 150)
    y0, y1 = max(0, ty - 150), min(h, ty + 150)
    if x1 - x0 < 30 or y1 - y0 < 30:
        return 0.0
    diff = np.abs(before[y0:y1, x0:x1].astype(np.float32) - after[y0:y1, x0:x1].astype(np.float32)).mean(axis=2)
    cx, cy = tx - x0, ty - y0
    mx0, mx1 = max(0, cx - 35), min(diff.shape[1], cx + 115)
    my0, my1 = max(0, cy - 30), min(diff.shape[0], cy + 115)
    mask = np.ones(diff.shape, dtype=bool)
    mask[my0:my1, mx0:mx1] = False
    return float(diff[mask].mean()) if mask.any() else 0.0


def _body_change_ratio(before: Optional[np.ndarray], after: np.ndarray) -> Optional[float]:
    if before is None or before.shape != after.shape:
        return None
    h, _ = after.shape[:2]
    y0, y1 = int(0.095 * h), int(0.84 * h)
    if y1 <= y0:
        return None
    g1 = cv2.cvtColor(before[y0:y1], cv2.COLOR_BGR2GRAY).astype(np.int16)
    g2 = cv2.cvtColor(after[y0:y1], cv2.COLOR_BGR2GRAY).astype(np.int16)
    return float((np.abs(g1 - g2) > 20).mean())


_REJECTION_PHRASES = (
    "can't be used",
    "cannot be used",
    "unlikely to be of any use",
    "some other item is needed",
    "doesn't fit here",
    "won't work here",
    "not usable here",
)


def _is_item_rejection_text(text: str) -> bool:
    low = text.lower()
    return any(p in low for p in _REJECTION_PHRASES)


def _clear_progress_locks(st: VLMSession, target_scene: Optional[VLMScene] = None) -> None:
    for s in st.scenes.values():
        s.dead_pts.clear()
        s.dead_uses.clear()
        s.exhausted_at_inv = None
    if target_scene is not None:
        target_scene.clues.clear()


def _shift_inv_names_after_consume(st: VLMSession, consumed_slot: Optional[int]) -> None:
    if consumed_slot is None:
        return
    new_map: Dict[int, str] = {}
    for k, v in sorted(st.inv_names.items()):
        if k < consumed_slot:
            new_map[k] = v
        elif k > consumed_slot:
            new_map[k - 1] = v
    st.inv_names = new_map


def _near_inventory_bar(xy: Optional[List[int]], w: int, h: int) -> bool:
    if not xy or len(xy) != 2:
        return False
    bx, by, bw, _ = CONFIG["inventory_bar"]
    x0 = round(bx * w / 1600) - 25
    y0 = round(by * h / 900) - 40
    x1 = round((bx + bw) * w / 1600) + 25
    return x0 <= xy[0] <= x1 and xy[1] >= y0


def _process_previous(
    st: VLMSession,
    obs: dict,
    bgr: np.ndarray,
    cur_scene: VLMScene,
    cur_inv_count: int,
    w: int,
    h: int,
) -> None:
    prev = obs.get("previous")
    meta = st.last_meta
    st.last_meta = None
    if not isinstance(prev, dict) or meta is None:
        st.pending_step2 = None
        st.macro_queue.clear()
        return
    if not str(prev.get("policy", "")).endswith("vlm_agent:decide"):
        st.pending_step2 = None
        st.macro_queue.clear()
        return

    kind = meta.get("kind")
    change = float(prev.get("change", 0.0))
    prev_xy = (prev.get("action") or {}).get("xy")
    prev_scene = st.scenes.get(meta.get("scene", ""))
    scene_changed = prev_scene is not None and cur_scene.id != prev_scene.id

    if scene_changed:
        st.modal_dry_streak = 0

    if kind == "select_slot":
        if scene_changed:
            st.pending_step2 = None
        return
    if kind == "drop_item":
        st.held_slot_pt = None
        st.held_slot_idx = None
        _save_memory(st)
        return

    cursor_on_bar = _near_inventory_bar(prev_xy, w, h)
    if not cursor_on_bar and kind != "use_item" and st.last_use_scene is not None:
        if cur_inv_count < st.confirmed_inv_count:
            st.item_consumed_alert = True
            _shift_inv_names_after_consume(st, st.last_use_slot)
            _clear_progress_locks(st, st.scenes.get(st.last_use_scene))
            if st.history and "use S" in str(st.history[-1].get("summary", "")):
                st.history[-1]["outcome"] = f"SUCCESS (ITEM CONSUMED, inv {st.confirmed_inv_count}->{cur_inv_count})"
        st.last_use_scene = None
        st.last_use_slot = None

    inv_grew = (not cursor_on_bar) and cur_inv_count > st.last_inv_count
    inv_shrank = cur_inv_count < st.last_inv_count
    body_ch = _body_change_ratio(st.prev_bgr, bgr)
    eff_change = body_ch if body_ch is not None else change

    if kind == "use_item":
        st.macro_queue.clear()
        st.just_backed_from = None
        roi_d = _local_roi_diff(st.pre_use_bgr, bgr, prev_xy)
        st.pre_use_bgr = None
        st.last_use_scene = cur_scene.id
        st.last_use_slot = meta.get("slot")
        has_banner = (not obs.get("simulated")) and _has_top_narration(bgr)
        effective = (
            scene_changed
            or eff_change >= 0.015
            or (not has_banner and roi_d >= 4.0)
            or (bool(obs.get("simulated")) and inv_shrank)
        )
        if effective:
            st.modal_dry_streak = 0
            st.held_slot_pt = None
            st.held_slot_idx = None
            st.new_item_alert = False
            st.item_consumed_alert = True
            if inv_shrank:
                _shift_inv_names_after_consume(st, meta.get("slot"))
            _clear_progress_locks(st, prev_scene)
            outcome = (
                f"SUCCESS -> {cur_scene.id}"
                if scene_changed
                else f"SUCCESS (change={eff_change:.3f}, roi={roi_d:.1f})"
            )
        else:
            st.modal_dry_streak += 1
            if not inv_shrank:
                st.held_slot_pt = None
                st.held_slot_idx = None
            if prev_scene is not None and meta.get("norm_pt") is not None and meta.get("slot") is not None:
                sl = int(meta["slot"])
                nx, ny = int(meta["norm_pt"][0]), int(meta["norm_pt"][1])
                if all(
                    u[0] != sl or abs(nx - u[1]) > 50 or abs(ny - u[2]) > 50
                    for u in prev_scene.dead_uses
                ):
                    prev_scene.dead_uses.append((sl, nx, ny))
            outcome = f"NO EFFECT (change={eff_change:.4f})"
    elif kind == "combine_items":
        st.macro_queue.clear()
        st.just_backed_from = None
        st.held_slot_pt = None
        st.held_slot_idx = None
        st.pre_use_bgr = None
        if change >= 0.01 or cur_inv_count != st.last_inv_count:
            st.new_item_alert = True
            st.inv_names.clear()
            for s in st.scenes.values():
                s.dead_uses.clear()
                s.exhausted_at_inv = None
            outcome = f"COMBINED (inv {st.last_inv_count}->{cur_inv_count}, ch={change:.3f})"
        else:
            outcome = "NO EFFECT"
    elif kind == "back":
        st.macro_queue.clear()
        st.modal_dry_streak = 0
        if scene_changed and prev_scene is not None:
            st.just_backed_from = prev_scene.id
            prev_scene.exhausted_at_inv = st.confirmed_inv_count
            outcome = f"EXITED TO {cur_scene.id}"
        else:
            st.just_backed_from = None
            outcome = "NO EFFECT (already at root)"
    else:
        st.just_backed_from = None
        st.item_consumed_alert = False
        if inv_grew:
            st.macro_queue.clear()
            st.modal_dry_streak = 0
            st.new_item_alert = True
            if st.pending_pickup_name:
                st.inv_names[max(0, cur_inv_count - 1)] = st.pending_pickup_name
                st.pending_pickup_name = ""
            outcome = f"PICKED UP ITEM (inv {st.last_inv_count}->{cur_inv_count})"
            for s in st.scenes.values():
                s.dead_pts.clear()
                s.exhausted_at_inv = None
        elif scene_changed:
            st.macro_queue.clear()
            st.modal_dry_streak = 0
            if prev_scene is not None and meta.get("norm_pt") is not None:
                npt = (int(meta["norm_pt"][0]), int(meta["norm_pt"][1]))
                _record_portal(prev_scene, cur_scene.id, npt)
            outcome = f"OPENED SCENE {cur_scene.id}"
        elif eff_change >= 0.015:
            st.macro_queue.clear()
            st.modal_dry_streak = 0
            st.new_item_alert = False
            for s in st.scenes.values():
                s.exhausted_at_inv = None
            outcome = f"LOCAL CHANGE (change={eff_change:.3f})"
        else:
            st.modal_dry_streak += 1
            if _has_top_narration(bgr):
                st.macro_queue.clear()
            outcome = f"NO EFFECT (change={eff_change:.4f})"
            if prev_scene is not None and meta.get("norm_pt") is not None:
                npt = (int(meta["norm_pt"][0]), int(meta["norm_pt"][1]))
                if all(abs(npt[0] - d[0]) > 20 or abs(npt[1] - d[1]) > 20 for d in prev_scene.dead_pts):
                    prev_scene.dead_pts.append(npt)

    st.history.append({
        "scene": meta.get("scene"),
        "summary": meta.get("summary", kind),
        "outcome": outcome,
    })
    st.history = st.history[-25:]
    _save_memory(st)


def _is_near_dead(cur_scene: VLMScene, nx: int, ny: int, tol: int = 18) -> bool:
    return any(abs(nx - dx) <= tol and abs(ny - dy) <= tol for dx, dy in cur_scene.dead_pts)


def _is_near_dead_use(cur_scene: VLMScene, slot: int, nx: int, ny: int, tol: int = 50) -> bool:
    return any(sl == slot and abs(nx - dx) <= tol and abs(ny - dy) <= tol for sl, dx, dy in cur_scene.dead_uses)


def _blocked_exhausted_portal(
    st: VLMSession, cur_scene: VLMScene, nx: int, ny: int
) -> Optional[Tuple[str, int, int]]:
    if st.new_item_alert or st.item_consumed_alert:
        return None
    for dst_id, plist in cur_scene.portals.items():
        dst = st.scenes.get(dst_id)
        if dst is None:
            continue
        if not (dst_id == st.just_backed_from or _is_portal_exhausted(st, dst)):
            continue
        for px, py in plist:
            if abs(nx - px) <= 65 and abs(ny - py) <= 65:
                return dst_id, px, py
    return None


def _plan_to_action(
    st: VLMSession,
    obs: dict,
    bgr: np.ndarray,
    cur_scene: VLMScene,
    plan: dict,
    w: int,
    h: int,
    slots: Dict[int, Point],
    is_modal: bool,
) -> Optional[dict]:
    atype = str(plan.get("action_type", "tap")).strip().lower()
    reason = str(plan.get("reasoning", "")).strip()
    nx, ny = int(plan.get("x", 500)), int(plan.get("y", 500))

    # Treat explicit tap on bottom-right Back arrow identically to action_type="back"!
    if atype == "back" or (atype == "tap" and nx >= 880 and ny >= 880):
        bx, by = int(round(0.926 * (w - 1))), int(round(0.945 * (h - 1)))
        if _in_forbidden_hud(bx, by, w, h):
            return None
        st.last_meta = {"kind": "back", "scene": cur_scene.id, "summary": f"back ({reason[:60]})"}
        return {"id": obs["id"], "op": "tap", "xy": [bx, by]}

    if atype == "use_item":
        slot = int(plan.get("slot", 0))
        tx, ty = _norm_to_px(nx, ny, w, h)
        slot_pt = slots.get(slot)
        if slot_pt is None or _in_forbidden_hud(tx, ty, w, h) or _in_forbidden_hud(slot_pt[0], slot_pt[1], w, h):
            return None
        st.pre_use_bgr = bgr.copy()
        st.held_slot_pt = slot_pt
        st.held_slot_idx = slot
        st.pending_step2 = {
            "kind": "use_item",
            "scene": cur_scene.id,
            "slot": slot,
            "xy": [tx, ty],
            "norm_pt": (nx, ny),
            "summary": f"use S{slot} on ({nx},{ny}) ({reason[:50]})",
        }
        st.last_meta = {"kind": "select_slot", "scene": cur_scene.id, "slot": slot}
        return {"id": obs["id"], "op": "tap", "xy": [int(slot_pt[0]), int(slot_pt[1])]}

    if atype == "combine_items":
        s1, s2 = int(plan.get("slot", 0)), int(plan.get("slot2", 1))
        p1, p2 = slots.get(s1), slots.get(s2)
        if p1 is None or p2 is None or s1 == s2:
            return None
        st.held_slot_pt = p1
        st.pending_step2 = {
            "kind": "combine_items",
            "scene": cur_scene.id,
            "xy": [int(p2[0]), int(p2[1])],
            "summary": f"combine S{s1}+S{s2} ({reason[:50]})",
        }
        st.last_meta = {"kind": "select_slot", "scene": cur_scene.id, "slot": s1}
        return {"id": obs["id"], "op": "tap", "xy": [int(p1[0]), int(p1[1])]}

    if atype == "drag":
        tx_n, ty_n = int(plan.get("to_x", nx)), int(plan.get("to_y", ny))
        x1, y1 = _norm_to_px(nx, ny, w, h)
        x2, y2 = _norm_to_px(tx_n, ty_n, w, h)
        if _in_forbidden_hud(x1, y1, w, h) or _in_forbidden_hud(x2, y2, w, h):
            return None
        st.last_meta = {
            "kind": "drag",
            "scene": cur_scene.id,
            "norm_pt": (nx, ny),
            "summary": f"drag ({nx},{ny})->({tx_n},{ty_n}) ({reason[:50]})",
        }
        return {"id": obs["id"], "op": "drag", "xy": [x1, y1], "to": [x2, y2]}

    px, py = _norm_to_px(nx, ny, w, h)
    if _in_forbidden_hud(px, py, w, h):
        return None

    st.macro_queue.clear()
    if not is_modal and not obs.get("simulated"):
        for pt in (plan.get("backup_taps") or [])[:2]:
            if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                continue
            bx_n, by_n = int(pt[0]), int(pt[1])
            if abs(bx_n - nx) <= 30 and abs(by_n - ny) <= 30:
                continue
            if _is_near_dead(cur_scene, bx_n, by_n) or _blocked_exhausted_portal(st, cur_scene, bx_n, by_n):
                continue
            bpx, bpy = _norm_to_px(bx_n, by_n, w, h)
            if _in_forbidden_hud(bpx, bpy, w, h):
                continue
            st.macro_queue.append({
                "scene": cur_scene.id,
                "xy": [bpx, bpy],
                "norm_pt": (bx_n, by_n),
                "summary": f"macro tap ({bx_n},{by_n})",
            })

    st.last_meta = {
        "kind": "tap",
        "scene": cur_scene.id,
        "norm_pt": (nx, ny),
        "summary": f"tap ({nx},{ny}) ({reason[:55]})",
    }
    return {"id": obs["id"], "op": "tap", "xy": [px, py]}


def decide(obs, bgr):
    """Propose one semantically grounded action via Gemini + Semantic Room Frontier + Symbolic Memory."""
    api_key = get_api_key()
    if not api_key:
        return None
    if not isinstance(obs, dict) or bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3:
        return None
    if float(bgr.std()) < 1.0:
        return None

    st = _get_session(obs)
    if st.consecutive_errors >= 4:
        return None

    w, h = _size(obs, bgr)
    slots = _slot_centers(obs, w, h)
    cur_inv_count = len(obs.get("inventory") or [])
    prev_action = (obs.get("previous") or {}).get("action") if isinstance(obs.get("previous"), dict) else None
    prev_xy = prev_action.get("xy") if isinstance(prev_action, dict) else None
    was_select = isinstance(st.last_meta, dict) and st.last_meta.get("kind") == "select_slot"
    was_drop = isinstance(st.last_meta, dict) and st.last_meta.get("kind") == "drop_item"

    cur_scene, _ = _find_or_create_scene(st, obs, bgr)
    _process_previous(st, obs, bgr, cur_scene, cur_inv_count, w, h)
    st.prev_bgr = bgr.copy()
    cur_scene.visits += 1
    st.last_scene_id = cur_scene.id
    if not was_select:
        st.last_inv_count = cur_inv_count
        st.last_inv_map = slots
        if not was_drop and not _near_inventory_bar(prev_xy, w, h):
            st.confirmed_inv_count = cur_inv_count

    # Step 1: Finish 2-turn use_item or combine_items without an extra VLM call.
    if st.pending_step2 is not None:
        step2 = st.pending_step2
        st.pending_step2 = None
        if step2["scene"] == cur_scene.id:
            xy = step2["xy"]
            if not _in_forbidden_hud(xy[0], xy[1], w, h):
                st.last_meta = {
                    "kind": step2["kind"],
                    "scene": cur_scene.id,
                    "slot": step2.get("slot"),
                    "norm_pt": step2.get("norm_pt"),
                    "summary": step2["summary"],
                }
                return {"id": obs["id"], "op": "tap", "xy": [int(xy[0]), int(xy[1])]}

    # Step 2: Drop any unconsumed item left attached to the cursor in live Steam.
    occupied_slots = {int(e["slot"]) for e in (obs.get("inventory") or []) if isinstance(e, dict) and "slot" in e}
    if not obs.get("simulated"):
        if st.held_slot_pt is None and st.held_slot_idx is not None:
            if st.held_slot_idx not in occupied_slots and st.held_slot_idx in slots:
                st.held_slot_pt = slots[st.held_slot_idx]
            else:
                st.held_slot_idx = None
        if st.held_slot_pt is not None:
            drop_pt = st.held_slot_pt
            st.held_slot_pt = None
            st.held_slot_idx = None
            if not _in_forbidden_hud(drop_pt[0], drop_pt[1], w, h):
                st.last_meta = {"kind": "drop_item", "scene": cur_scene.id, "summary": "drop held item"}
                return {"id": obs["id"], "op": "tap", "xy": [int(drop_pt[0]), int(drop_pt[1])]}

    modal_box = None if obs.get("simulated") else _detect_closeup_box(bgr)
    is_modal = modal_box is not None

    # Step 2b: Cap unproductive close-up tapping (4 consecutive dry taps inside a close-up -> auto exit!).
    if is_modal and st.modal_dry_streak >= 4:
        bx, by = int(round(0.926 * (w - 1))), int(round(0.945 * (h - 1)))
        if not _in_forbidden_hud(bx, by, w, h):
            st.modal_dry_streak = 0
            st.last_meta = {"kind": "back", "scene": cur_scene.id, "summary": "modal dry-cap back"}
            print(f"[VLM-CAP {cur_scene.id}:{cur_scene.name}] 4 dry taps in modal -> auto back", file=sys.stderr, flush=True)
            _save_memory(st)
            return {"id": obs["id"], "op": "tap", "xy": [bx, by]}

    # Step 3: Fast macro_queue backup tap in main room.
    while st.macro_queue and not is_modal:
        nxt = st.macro_queue.pop(0)
        if nxt["scene"] != cur_scene.id:
            st.macro_queue.clear()
            break
        nx, ny = nxt["norm_pt"]
        if _is_near_dead(cur_scene, nx, ny) or _blocked_exhausted_portal(st, cur_scene, nx, ny):
            continue
        xy = nxt["xy"]
        if not _in_forbidden_hud(xy[0], xy[1], w, h):
            st.last_meta = {
                "kind": "tap",
                "scene": cur_scene.id,
                "norm_pt": (nx, ny),
                "summary": nxt["summary"],
            }
            print(f"[VLM-MACRO {cur_scene.id}:{cur_scene.name}] -> fast tap ({nx},{ny})", file=sys.stderr, flush=True)
            return {"id": obs["id"], "op": "tap", "xy": [int(xy[0]), int(xy[1])]}

    model = _get_config("TRICKY_GEMINI_MODEL", _DEFAULT_MODEL)

    # Step 4: One-shot semantic object scan when entering any new live main room!
    if not is_modal and not cur_scene.frontier_scanned and not obs.get("simulated"):
        _scan_room_frontier(api_key, model, st, cur_scene, bgr, w, h)

    frontier = _remaining_frontier(st, cur_scene, bgr, is_modal, w, h, cursor_xy=prev_xy)
    annotated = _annotate_frame(st, bgr, cur_scene, frontier)
    ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 78])
    if not ok:
        return None
    jpeg_b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    extra_images: List[str] = []
    if modal_box is not None:
        zoom_img = _annotate_closeup_zoom(bgr, modal_box, cur_scene)
        if zoom_img is not None:
            ok_z, buf_z = cv2.imencode(".jpg", zoom_img, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if ok_z:
                extra_images.append(base64.b64encode(buf_z.tobytes()).decode("ascii"))

    extra_warn = ""
    for attempt in range(2):
        prompt = _build_user_prompt(st, obs, cur_scene, frontier, is_modal, extra_warning=extra_warn)
        try:
            if extra_images:
                plan = _call_gemini(api_key, model, jpeg_b64, prompt, extra_images=extra_images)
            else:
                plan = _call_gemini(api_key, model, jpeg_b64, prompt)
            st.consecutive_errors = 0
        except urllib.error.HTTPError as exc:
            if exc.code != 429:
                st.consecutive_errors += 1
            print(f"[VLM] API error ({st.consecutive_errors}/4): {exc}", file=sys.stderr, flush=True)
            return None
        except Exception as exc:
            st.consecutive_errors += 1
            print(f"[VLM] API error ({st.consecutive_errors}/4): {exc}", file=sys.stderr, flush=True)
            return None

        sname = str(plan.get("scene_name", "")).strip()
        if sname:
            cur_scene.name = sname
        pickup_nm = str(plan.get("pickup_item_name", "")).strip()
        if pickup_nm:
            st.pending_pickup_name = pickup_nm
        top_text = str(plan.get("top_text", "")).strip()

        # Self-healing drop if the game reports a stuck held item!
        if top_text and _is_item_rejection_text(top_text) and not obs.get("simulated"):
            drop_slot = next((i for i in range(int(CONFIG["inventory_slots"])) if i not in occupied_slots), 0)
            drop_pt = slots.get(drop_slot)
            if drop_pt is not None and not _in_forbidden_hud(drop_pt[0], drop_pt[1], w, h):
                st.held_slot_pt = None
                st.held_slot_idx = None
                st.macro_queue.clear()
                st.last_meta = {"kind": "drop_item", "scene": cur_scene.id, "summary": f"self-heal drop to S{drop_slot}"}
                print(
                    f"[VLM-HEAL {cur_scene.id}] rejection text={top_text!r} -> dropping stuck cursor item to S{drop_slot}",
                    file=sys.stderr,
                    flush=True,
                )
                _save_memory(st)
                return {"id": obs["id"], "op": "tap", "xy": [int(drop_pt[0]), int(drop_pt[1])]}

        if top_text:
            tagged = f"[{cur_scene.id}] {top_text}"
            if tagged not in st.clues:
                st.clues.append(tagged)
            if top_text not in cur_scene.clues:
                cur_scene.clues.append(top_text)
        for oc in (plan.get("observed_clues") or [])[:3]:
            oc_s = str(oc).strip()
            if oc_s and len(oc_s) <= 45 and "missing" not in oc_s.lower() and "need" not in oc_s.lower():
                if oc_s not in cur_scene.clues:
                    cur_scene.clues.append(oc_s)
        cur_scene.clues = cur_scene.clues[-6:]
        st.clues = st.clues[-24:]

        atype = str(plan.get("action_type", "tap")).strip().lower()
        nx, ny = int(plan.get("x", 500)), int(plan.get("y", 500))
        slot = int(plan.get("slot", 0))

        violation = ""
        if atype in ("tap", "drag") and _is_near_dead(cur_scene, nx, ny):
            violation = (
                f"Coordinate ({nx},{ny}) ALREADY had NO EFFECT (RED X in {cur_scene.id}). "
                f"Pick one of the UNEXPLORED GREEN objects [1]..[{len(frontier)}], or return action_type='back'."
            )
        elif atype == "use_item" and _is_near_dead_use(cur_scene, slot, nx, ny):
            violation = (
                f"Using S{slot} near ({nx},{ny}) ALREADY FAILED in {cur_scene.id}! "
                f"Pick an UNEXPLORED GREEN object or a different open portal."
            )
        elif atype == "tap" and not (nx >= 880 and ny >= 880):
            blk = _blocked_exhausted_portal(st, cur_scene, nx, ny)
            if blk is not None:
                dst_id, px, py = blk
                violation = (
                    f"Portal {dst_id} at ({px},{py}) is ORANGE EXHAUSTED (no new items since backing out)! "
                    f"You MUST pick an UNEXPLORED GREEN object [1]..[{len(frontier)}] in {cur_scene.id} instead!"
                )

        if violation:
            if attempt == 0:
                extra_warn = violation
                continue
            if is_modal:
                bx, by = int(round(0.926 * (w - 1))), int(round(0.945 * (h - 1)))
                st.last_meta = {"kind": "back", "scene": cur_scene.id, "summary": "frontier-guard back"}
                print(f"[VLM-GUARD {cur_scene.id}] blocked loop -> back", file=sys.stderr, flush=True)
                _save_memory(st)
                return {"id": obs["id"], "op": "tap", "xy": [bx, by]}
            if frontier:
                fnm, fx, fy = frontier[0]
                fpx, fpy = _norm_to_px(fx, fy, w, h)
                st.last_meta = {
                    "kind": "tap",
                    "scene": cur_scene.id,
                    "norm_pt": (fx, fy),
                    "summary": f"frontier-guard tap [1] {fnm} ({fx},{fy})",
                }
                print(f"[VLM-GUARD {cur_scene.id}] blocked loop -> unexplored [1] {fnm} ({fx},{fy})", file=sys.stderr, flush=True)
                _save_memory(st)
                return {"id": obs["id"], "op": "tap", "xy": [fpx, fpy]}

        action = _plan_to_action(st, obs, bgr, cur_scene, plan, w, h, slots, is_modal)
        if action is None and attempt == 0:
            extra_warn = f"Previous target ({nx},{ny}) was inside a forbidden HUD area. Pick a valid gameplay target or action_type='back'."
            continue

        if action is not None:
            print(
                f"[VLM {cur_scene.id}:{cur_scene.name}] text={top_text!r} -> {atype} ({nx},{ny}) | {plan.get('reasoning', '')}",
                file=sys.stderr,
                flush=True,
            )
            _append_trace(st, {
                "id": obs["id"],
                "scene": cur_scene.id,
                "scene_name": cur_scene.name,
                "top_text": top_text,
                "plan": plan,
                "action": action,
            })
            _save_memory(st)
            return action

    return None
