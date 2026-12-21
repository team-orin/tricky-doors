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
from models import recovery, tool_feedback

Point = Tuple[int, int]
FrontierItem = Tuple[str, int, int]  # (name, nx, ny)
_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_MODEL = "gemini-3-flash-preview"
_FAST_MODEL = "gemini-4-hydrogen"
_PLANNER_CHAIN: List[Tuple[str, Optional[dict]]] = [
    ("gemini-3-flash-preview", {"thinkingLevel": "low"}),
    ("gemini-4-hydrogen", {"thinkingBudget": 0}),
    ("gemini-3.1-flash-lite", None),
    ("gemini-3.5-flash-lite", None),
    ("gemini-3.6-flash", {"thinkingBudget": 0}),
    ("gemini-robotics-er-2-preview", {"thinkingBudget": 0}),
    ("gemini-3.5-flash", {"thinkingBudget": 0}),
    ("gemma-4-26b-a4b-it", {"thinkingLevel": "MINIMAL"}),
    ("gemini-3.8-flash", {"thinkingBudget": 0}),
    ("gemini-3.7-flash", {"thinkingBudget": 0}),
    ("gemini-flash-latest", {"thinkingBudget": 0}),
    ("gemma-4-31b-it", {"thinkingLevel": "MINIMAL"}),
]
_FAST_CHAIN: List[Tuple[str, Optional[dict]]] = [
    ("gemini-4-hydrogen", {"thinkingBudget": 0}),
    ("gemini-3-flash-preview", {"thinkingLevel": "low"}),
    ("gemini-3.1-flash-lite", None),
    ("gemini-3.5-flash-lite", None),
    ("gemma-4-26b-a4b-it", {"thinkingLevel": "MINIMAL"}),
    ("gemini-robotics-er-2-preview", {"thinkingBudget": 0}),
    ("gemini-3.5-flash", {"thinkingBudget": 0}),
    ("gemini-3.6-flash", {"thinkingBudget": 0}),
    ("gemma-4-31b-it", {"thinkingLevel": "MINIMAL"}),
]
_MODEL_CHAIN = _PLANNER_CHAIN
_FAST_MODELS = {"gemma-4-26b-a4b-it", "gemma-4-31b-it", "gemini-4-hydrogen", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"}
_MIN_CALL_INTERVAL = 2.5
_PLANNER_MIN_INTERVAL = 4.5
_LAST_CALL_BY_MODEL: Dict[str, float] = {}
_MODEL_MIN_GAP: Dict[str, float] = {}
_MODEL_COOLDOWN: Dict[str, float] = {}
_MODEL_429_STREAK: Dict[str, int] = {}
_LAST_USED_MODEL: str = _DEFAULT_MODEL
_CLOUD_BACKOFF_UNTIL: float = 0.0

_TOOLTIP_PROMPT = """This is a cropped strip right above the Tricky Doors inventory bar.
Read the EXACT white item name text inside the dark rectangular tooltip box (e.g. "Ritual knife", "Broomstick", "Candle", "Key with balls").
If NO tooltip box with white text is visible, return an empty string.
Return ONLY valid JSON: {"item_name": ""}"""

_CLOSEUP_SCAN_PROMPT = """You are scanning a zoomed close-up view in "Tricky Doors".
The coordinate grid on THIS image goes from 0 (left/top edge of THIS image) to 1000 (right/bottom edge of THIS image).
If this close-up is ONLY a flat static parchment/note/sign/diagram with printed drawings/text and NO physical loose items or mechanisms on it, return {"scene_name": "clue parchment", "objects": []}!
Otherwise inspect EVERY corner, shelf, edge, surface, and underneath papers/cloths inside THIS image and list EVERY distinct physical object or interactive part:
- Small loose items (keys, nails, pins, screws, coins, gems, rings, matches, handles, tools)
- Folded papers, notes, cloths, bundles, sacks/bags, ropes/ties (things that can be lifted, untied, or cut!)
- Books, jars, bottles, pots, bowls, weights, chests, boxes, drawers, doors, latches, keyholes, switches, dials
Order by HIGHEST priority first (loose/hidden items, folded papers/cloths, tied bundles, keyholes/latches first!).
Return ONLY valid JSON using 0..1000 coordinates RELATIVE TO THIS IMAGE:
{"scene_name": "short descriptive name", "objects": [{"name": "short descriptive name", "x": 0, "y": 0}]}"""

_RESCAN_PROMPT = """Look at this "Tricky Doors" room screenshot with a 0..1000 coordinate grid.
Every spot marked with a P:SXX / P:SXX! badge or RED 'X' has ALREADY been checked!
Scan EVERY REMAINING UNCHECKED PART of the room very carefully for smaller or subtle interactive objects we MISSED:
- Upper/lower cupboard doors, small locked compartments, drawers, latches, panels
- Tied sacks/bags/pouches, barrels, buckets, stools, loose items on the floor/shelves/tables
- Wall niches, pictures, switches, hanging items, rugs, floor cracks, window latches
List 8 to 12 SPECIFIC unchecked objects whose (x, y) coordinates are at least 45 units away from every P:SXX badge and RED 'X'.
IGNORE the bottom HUD (Menu, inventory bar, Hint, Back) and top-right Coins.
Return ONLY valid JSON:
{"objects": [{"name": "short descriptive name", "x": 0, "y": 0}]}"""

_FRONTIER_PROMPT = """You are scanning a "Tricky Doors" escape-room scene for the first time.
The image has a 0..1000 coordinate grid overlay (x: 0 left -> 1000 right, y: 0 top -> 1000 bottom).
IGNORE the bottom HUD (Menu icon, inventory bar, Hint lightbulb, Back button) and top-right Coins.
List EVERY distinct potentially interactive object or obstacle in this room — especially:
- ALL doors, archways, gates, staircases, passages, trapdoors, floor hatches
- ALL drawers, dressers, wall cabinets, closets, side tables, nightstands, desks, shelves
- ALL boxes, chests, safes, locks, padlocks, electrical panels, switches, puzzle boards/mechanisms
- ALL cobwebs (in upper corners, walls, ceilings, alcoves), tied sacks/bags/pouches, barrels, crates, buckets
- ALL hanging objects (keys, ropes, chains, herbs, masks, lanterns, paintings, frames, clocks, curtains)
- ALL tables, bottles, jars, books, cauldrons, scales, lamps, candles, torches
- ALL windows, fireplaces, stoves, aquariums, cushions/pillows, overturned chairs, rugs, loose floorboards, plants

Order them by HIGHEST priority first (doors, cabinets, chests, sacks, cobwebs, loose/hanging items, puzzle panels first!).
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
4. CROSS-SCENE TOOL & ITEM COMBINATION: Check your CURRENT INVENTORY against BOTH the current screen AND OTHER SCENES & VERIFIED CLUES!
   - When an item solves an earlier obstacle (e.g. key -> locked door/drawer/box/cabinet/trapdoor; knife/ritual knife/scissors -> pillow/sack/bag/rope/tape; broom/broomstick -> cobwebs in walls/corners OR reaching high hanging items; poker/shovel -> fireplace coals; magnet/hook/tongs -> water/hole key; match -> candle/stove/fireplace; screwdriver -> screws; handle -> window/door/drawer), tap that scene's portal FIRST, then use action_type="use_item"!
   - If two inventory items clearly combine (e.g. rope + magnet/hook, broken parts, handle + blade, match + matchbox), use action_type="combine_items" with slot and slot2!
5. CLOSE-UP PRECISION & EFFICIENCY: Inside a close-up modal, target ONLY real interactive parts (switches/levers — tap OR drag UP/DOWN/LEFT/RIGHT; small keys/chips/coins/notes; drawer handles; latches; puzzle buttons/dials/locks).
   - If you see a small collectible item (key, note, coin, gem) and your first tap missed slightly, inspect the zoomed image #2 ruler closely and tap DIRECTLY on the object's center before giving up!
   - If a close-up explicitly needs a tool you do NOT have yet (e.g. "It's locked", "currently inactive", "hand will not fit"), IMMEDIATELY return action_type="back" instead of clicking random background wood/fabric!
6. PUZZLES, DIALS, CODES & ROOM TRANSITIONS:
   - If you see an open doorway, path, gate, archway, or staircase leading to ANOTHER ROOM, explore it — episodes have multiple rooms!
   - If you see a numeric keypad, symbol lock, dial puzzle, color code, sliding tile puzzle, or rotating mechanism, inspect KNOWN CLUES and interact step-by-step (tap buttons/dials or drag sliders/levers)!
   - VISUAL CLUE TRANSCRIPTION: Whenever you see a visual pattern/clue (lit vs unlit grid/monitors/lights, symbol order, numbers, Roman numerals, colors, clock hands, map, note), transcribe the EXACT spatial pattern verbatim into "observed_clues" (e.g. "3x3 grid lit: R1=001 R2=101 R3=010" or "symbols: spear=III, axe=IX, sword=IV")!
7. NEVER click RED 'X' spots, FAILED ITEM USES, or ORANGE 'P:SXX!' exhausted close-up portals!
8. IGNORE any floating item icon attached directly beside the pointy mouse cursor arrow — that is a held item, NOT a collectible object in the room!

Return ONLY valid JSON with these exact keys:
{
  "scene_name": "short descriptive name",
  "top_text": "exact white narration text at top if visible, else empty string",
  "pickup_item_name": "exact item name if a centered brown item-pickup card is on screen, else empty string",
  "inventory_items": {"0": "name of item visible in S0", "1": "name of item in S1"},
  "observed_clues": ["concrete visible codes/symbols/numbers/locks seen on screen, NOT guesses"],
  "reasoning": "1-2 concise sentences explaining why this action is best next",
  "target": "visible object under the target point; empty for non-use actions",
  "expected_effect": "observable physical change predicted for use_item, not a claim of success",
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
    is_modal: bool = False
    clues: List[str] = field(default_factory=list)
    portals: Dict[str, List[Point]] = field(default_factory=dict)    # dest_sid -> list of entry (nx, ny)
    frontier: List[FrontierItem] = field(default_factory=list)       # semantic objects [(name, nx, ny), ...]
    frontier_scanned: bool = False
    frontier_rescans: int = 0
    dead_pts: List[Point] = field(default_factory=list)              # 0..1000 normalized coords with no effect
    dead_uses: List[Tuple[int, int, int]] = field(default_factory=list)  # (slot, nx, ny) failed use_item
    exhausted_at_inv: Optional[int] = None                           # inv count when backed out (modals only)
    visits: int = 0
    clue_b64: str = ""                                               # compact visual clue snapshot (480px JPEG)


@dataclass
class VLMSession:
    session_id: str
    memory_path: Optional[Path] = None
    trace_path: Optional[Path] = None
    scenes: Dict[str, VLMScene] = field(default_factory=dict)
    clues: List[str] = field(default_factory=list)
    inv_names: Dict[int, str] = field(default_factory=dict)
    verified_inv: Dict[int, str] = field(default_factory=dict)
    slot_hashes: Dict[int, str] = field(default_factory=dict)
    inspected_slots: set = field(default_factory=set)
    dead_combines: List[Tuple[int, int]] = field(default_factory=list)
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
    tool_probes: set = field(default_factory=set)
    check_frame: Optional[np.ndarray] = None
    check_previous: Optional[dict] = None
    last_use_scene: Optional[str] = None
    last_use_slot: Optional[int] = None
    last_use_norm_pt: Optional[Point] = None
    held_slot_pt: Optional[Point] = None
    held_slot_idx: Optional[int] = None
    just_backed_from: Optional[str] = None
    modal_stack: List[str] = field(default_factory=list)
    modal_dry_streak: int = 0
    scene_dry_streak: int = 0
    modal_total_steps: int = 0
    active_puzzle_steps: int = 0
    in_active_puzzle: bool = False
    tool_phase_dry: int = 0
    new_item_alert: bool = False
    item_consumed_alert: bool = False
    consecutive_errors: int = 0
    routes: dict = field(default_factory=dict)
    recovery: dict = field(default_factory=dict)
    next_sid: int = 0


_SESSION: Optional[VLMSession] = None
_DOTENV_CACHE: Optional[Dict[str, str]] = None


def reset_state() -> None:
    """Clear in-memory session state (useful in tests)."""
    global _SESSION, _CLOUD_BACKOFF_UNTIL
    _SESSION = None
    _CLOUD_BACKOFF_UNTIL = 0.0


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
            "verified_inv": {str(k): v for k, v in st.verified_inv.items()},
            "slot_hashes": {str(k): v for k, v in st.slot_hashes.items()},
            "dead_combines": [list(p) for p in st.dead_combines[-30:]],
            "history": st.history[-25:],
            "routes": st.routes,
            "recovery": st.recovery,
            "next_sid": st.next_sid,
            "held_slot_idx": st.held_slot_idx,
            "scenes": {
                sid: {
                    "id": s.id,
                    "fp": s.fp,
                    "name": s.name,
                    "is_modal": s.is_modal,
                    "clues": s.clues[-10:],
                    "portals": {dst: [list(p) for p in pts[-6:]] for dst, pts in s.portals.items()},
                    "frontier": [[nm, x, y] for nm, x, y in s.frontier[:35]],
                    "frontier_scanned": s.frontier_scanned,
                    "frontier_rescans": s.frontier_rescans,
                    "dead_pts": [list(p) for p in s.dead_pts[-60:]],
                    "dead_uses": [list(u) for u in s.dead_uses[-60:]],
                    "exhausted_at_inv": s.exhausted_at_inv,
                    "visits": s.visits,
                    "clue_b64": s.clue_b64,
                }
                for sid, s in st.scenes.items()
            },
        }
        tmp = st.memory_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(st.memory_path)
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
        st.verified_inv = {int(k): str(v) for k, v in (data.get("verified_inv") or {}).items() if str(v).strip()}
        st.slot_hashes = {int(k): str(v) for k, v in (data.get("slot_hashes") or {}).items() if str(v).strip()}
        st.dead_combines = [
            (min(int(p[0]), int(p[1])), max(int(p[0]), int(p[1])))
            for p in (data.get("dead_combines") or [])
            if isinstance(p, (list, tuple)) and len(p) == 2
        ]
        # Repair any shifted/duplicate slot labels inherited from older memory versions so
        # the ground-truth tooltip inspector cleanly re-verifies them.
        seen_names: Dict[str, List[int]] = {}
        bad_slots = set()
        for sl_k, nm_v in st.verified_inv.items():
            seen_names.setdefault(nm_v.lower(), []).append(sl_k)
            m_ins = re.match(r"^inspectable_S(\d+)\b", nm_v)
            if m_ins and int(m_ins.group(1)) != sl_k:
                bad_slots.add(sl_k)
        for nm_k, sl_list in seen_names.items():
            if len(sl_list) > 1:
                bad_slots.update(sl_list)
        for sl_b in bad_slots:
            st.verified_inv.pop(sl_b, None)
            st.inv_names.pop(sl_b, None)
            st.slot_hashes.pop(sl_b, None)
        st.inspected_slots = set(st.verified_inv.keys())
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
            sc_name = str(raw.get("name", ""))
            is_mod = bool(raw.get("is_modal", False))
            if sid != "S00" and ("close-up" in sc_name.lower() or "closeup" in sc_name.lower()):
                is_mod = True
            st.scenes[sid] = VLMScene(
                id=str(raw.get("id", sid)),
                fp=[int(v) for v in raw.get("fp", [])],
                name=sc_name,
                is_modal=is_mod,
                clues=[str(c) for c in (raw.get("clues") or [])][-10:],
                portals=portals,
                frontier=frontier,
                frontier_scanned=bool(raw.get("frontier_scanned", False)),
                frontier_rescans=int(raw.get("frontier_rescans", 0)),
                dead_pts=[(int(p[0]), int(p[1])) for p in (raw.get("dead_pts") or [])],
                dead_uses=dead_uses,
                exhausted_at_inv=int(ex) if ex is not None else None,
                visits=int(raw.get("visits", 0)),
                clue_b64=str(raw.get("clue_b64", "") or ""),
            )
        for c in st.clues:
            m = re.match(r"^\[(S\d+)\]\s+(.+)$", c)
            if m and m.group(1) in st.scenes:
                sc = st.scenes[m.group(1)]
                if m.group(2) not in sc.clues:
                    sc.clues.append(m.group(2))
        st.next_sid = max([int(data.get("next_sid", 0))] +
                          [int(k[1:])+1 for k in st.scenes if k[1:].isdigit()])
        st.routes = data.get("routes") or {}
        st.recovery = data.get("recovery") or {}
        original_count = len(st.scenes)
        recovery.repair_rooms(st)
        if len(st.scenes) < original_count:
            backup = st.memory_path.with_suffix(".before-merge.json")
            try:
                with backup.open("xb") as out:
                    out.write(st.memory_path.read_bytes())
            except FileExistsError:
                pass
            except OSError as error:
                print("Memory backup failed:", error, file=sys.stderr)
                st.memory_path = None
        # Clean up stale overlapping portals where a locked modal was later superseded by a full room!
        if "S00" in st.scenes:
            st.scenes["S00"].clue_b64 = ""
            if re.search(r"\bS0[1-9]\b", st.scenes["S00"].name):
                st.scenes["S00"].name = "Main Room"
        for sc in st.scenes.values():
            room_pts: List[Point] = []
            for dst_id, pts in sc.portals.items():
                dst_sc = st.scenes.get(dst_id)
                if dst_sc is not None and not dst_sc.is_modal:
                    room_pts.extend(pts)
            if room_pts:
                for dst_id in list(sc.portals.keys()):
                    dst_sc = st.scenes.get(dst_id)
                    if dst_sc is not None and dst_sc.is_modal:
                        kept = [
                            p for p in sc.portals[dst_id]
                            if all(abs(p[0] - rp[0]) > 45 or abs(p[1] - rp[1]) > 45 for rp in room_pts)
                        ]
                        if kept:
                            sc.portals[dst_id] = kept
                        else:
                            del sc.portals[dst_id]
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


def _fingerprint(obs: dict, bgr: np.ndarray, modal_box: Optional[Tuple[int, int, int, int]] = None) -> List[int]:
    # Inside a framed close-up modal, fingerprint ONLY the bright modal interior so two different
    # close-ups over the same dimmed background room NEVER collide into the same scene ID!
    if modal_box is not None:
        mx, my, mw, mh = modal_box
        crop = bgr[max(0, my):my + mh, max(0, mx):mx + mw]
        if crop.size > 0 and crop.shape[0] >= 30 and crop.shape[1] >= 30:
            g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            t = cv2.resize(g, THUMB, interpolation=cv2.INTER_AREA)
            return [int(v) for v in t.flatten()]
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
    if mean_d <= 0.028 and changed_frac <= 0.14:
        return True, mean_d
    # Tolerate outdoor ambient motion (drifting clouds, swaying ropes/swings, water shimmer)
    # when overall spatial structure correlates strongly while remaining strict against distinct modals.
    ac, bc = a - a.mean(), b - b.mean()
    denom = float(np.linalg.norm(ac) * np.linalg.norm(bc))
    corr = float(np.dot(ac, bc) / denom) if denom > 1e-6 else 0.0
    if corr >= 0.89 and mean_d <= 0.068 and changed_frac <= 0.34:
        return True, mean_d
    return False, mean_d


def _find_or_create_scene(
    st: VLMSession,
    obs: dict,
    bgr: np.ndarray,
    modal_box: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[VLMScene, bool]:
    # First check if this frame already matches a known Room Hub (non-modal) using full-frame fingerprint,
    # preventing dark rooms from being misclassified as modals when a bright object triggers _detect_closeup_box.
    full_fp = _fingerprint(obs, bgr, modal_box=None)
    best_room, best_rd = None, 1e9
    for sc in st.scenes.values():
        if sc.is_modal:
            continue
        matched, d = _scenes_match(sc.fp, full_fp)
        if matched and d < best_rd:
            best_room, best_rd = sc, d
    if best_room is not None:
        return best_room, False
    # A previously mislabelled full room can be recovered even without an alias.
    for sc in st.scenes.values():
        if sc.is_modal and len(sc.portals) >= 2 and "(+)" not in sc.name:
            matched, d = _scenes_match(sc.fp, full_fp)
            if matched and d < .012:
                sc.is_modal = False
                return sc, False

    is_modal = modal_box is not None
    fp = _fingerprint(obs, bgr, modal_box=modal_box)
    best, best_d = None, 1e9
    for sc in st.scenes.values():
        # Allow frameless (+) inventory assembly views (is_modal=True, modal_box=None) to match cleanly on revisit!
        if sc.is_modal != is_modal and not ((not is_modal) and "(+)" in sc.name):
            continue
        matched, d = _scenes_match(sc.fp, fp)
        if matched and d < best_d:
            best, best_d = sc, d
    if best is not None:
        return best, False
    st.next_sid = max(len(st.scenes), st.next_sid)
    while f"S{st.next_sid:02d}" in st.scenes:
        st.next_sid += 1
    sid = f"S{st.next_sid:02d}"
    st.next_sid += 1
    sc = VLMScene(id=sid, fp=fp, is_modal=is_modal)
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
    # Never lock out a multi-room hub (non-modal scene with outgoing portals)
    # or an active solvable minigame ('Solve the puzzle').
    if dst is None or dst.exhausted_at_inv is None:
        return False
    if any("solve the puzzle" in c.lower() for c in dst.clues):
        return False
    is_leaf = dst.is_modal or len(dst.portals) == 0
    if not is_leaf:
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
    # Supersede stale portal entries at the same spot for OTHER destinations
    # (e.g., when a locked door/trapdoor close-up opens into a brand-new room!).
    for old_dst in list(prev_scene.portals.keys()):
        if old_dst == dst_id:
            continue
        kept = [p for p in prev_scene.portals[old_dst] if abs(npt[0] - p[0]) > 45 or abs(npt[1] - p[1]) > 45]
        if kept:
            prev_scene.portals[old_dst] = kept
        else:
            del prev_scene.portals[old_dst]
    plist = prev_scene.portals.setdefault(dst_id, [])
    if all(abs(npt[0] - p[0]) > 25 or abs(npt[1] - p[1]) > 25 for p in plist):
        plist.append(npt)


def _scene_unexplored_count(sc: Optional[VLMScene]) -> int:
    if sc is None or not sc.frontier:
        return 0
    portal_pts = _all_portal_points(sc)
    dead_tol = 22 if sc.is_modal else 35
    portal_tol = 35 if sc.is_modal else 55
    cnt = 0
    for _, nx, ny in sc.frontier:
        if any(abs(nx - dx) <= dead_tol and abs(ny - dy) <= dead_tol for dx, dy in sc.dead_pts):
            continue
        if any(abs(nx - ptx) <= portal_tol and abs(ny - pty) <= portal_tol for ptx, pty in portal_pts):
            continue
        cnt += 1
    return cnt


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
) -> Tuple[List[FrontierItem], bool]:
    """Filter scene's semantic object checklist to ONLY truly unexplored objects.

    Works for BOTH main rooms and close-up modals (tabletops, shelves, workbenches).
    Returns (items, is_fallback). When is_fallback is True, all scanned semantic
    objects have already been tried.
    """
    portal_pts = _all_portal_points(cur_scene)
    dead_tol = 22 if is_modal else 35
    portal_tol = 35 if is_modal else 55
    out: List[FrontierItem] = []
    for nm, nx, ny in cur_scene.frontier:
        px, py = _norm_to_px(nx, ny, w, h)
        if _in_forbidden_hud(px, py, w, h):
            continue
        if any(abs(nx - dx) <= dead_tol and abs(ny - dy) <= dead_tol for dx, dy in cur_scene.dead_pts):
            continue
        if any(abs(nx - ptx) <= portal_tol and abs(ny - pty) <= portal_tol for ptx, pty in portal_pts):
            continue
        out.append((nm, nx, ny))
    if is_modal:
        return out[:10], (len(out) == 0)
    if not out:
        return _propose_fallback_markers(bgr, cur_scene, w, h, max_markers=8, cursor_xy=cursor_xy), True
    return out[:12], False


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
    frontier: Optional[List[FrontierItem]] = None,
    clean_puzzle: bool = False,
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
    fine_step = 100 if clean_puzzle else (25 if len(cur_scene.dead_pts) >= 1 else 50)
    for step in range(fine_step, 1000, fine_step):
        px_full = step * (w - 1) / 1000.0
        py_full = step * (h - 1) / 1000.0
        if x0 <= px_full <= x1:
            gx = int(round((px_full - x0) * scale))
            col = (0, 255, 255) if step % 100 == 0 else ((170, 220, 170) if step % 50 == 0 else (120, 170, 140))
            cv2.line(ov, (gx, 0), (gx, nh - 1), col, 1)
            if step % 50 == 0:
                cv2.putText(vis, str(step), (gx + 2, nh - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 0), 2)
                cv2.putText(vis, str(step), (gx + 2, nh - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1)
        if y0 <= py_full <= y1:
            gy = int(round((py_full - y0) * scale))
            col = (0, 255, 255) if step % 100 == 0 else ((170, 220, 170) if step % 50 == 0 else (120, 170, 140))
            cv2.line(ov, (0, gy), (target_w - 1, gy), col, 1)
            if step % 50 == 0:
                cv2.putText(vis, str(step), (3, gy - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 0), 2)
                cv2.putText(vis, str(step), (3, gy - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1)
    vis = cv2.addWeighted(ov, 0.14 if clean_puzzle else 0.22, vis, 0.86 if clean_puzzle else 0.78, 0)

    # On active 'Solve the puzzle' panels, NEVER paint green circles or red X's over LEDs/symbols/dials!
    if clean_puzzle:
        return vis

    for dx, dy in cur_scene.dead_pts[-25:]:
        px_full = dx * (w - 1) / 1000.0
        py_full = dy * (h - 1) / 1000.0
        if x0 <= px_full <= x1 and y0 <= py_full <= y1:
            px = int(round((px_full - x0) * scale))
            py = int(round((py_full - y0) * scale))
            cv2.line(vis, (px - 6, py - 6), (px + 6, py + 6), (40, 40, 255), 2)
            cv2.line(vis, (px - 6, py + 6), (px + 6, py - 6), (40, 40, 255), 2)
            lbl = f"{dx},{dy}"
            cv2.putText(vis, lbl, (px + 8, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 0, 0), 2)
            cv2.putText(vis, lbl, (px + 8, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (90, 90, 255), 1)

    for idx, (_, mx_n, my_n) in enumerate(frontier or [], 1):
        px_full = mx_n * (w - 1) / 1000.0
        py_full = my_n * (h - 1) / 1000.0
        if x0 <= px_full <= x1 and y0 <= py_full <= y1:
            px = int(round((px_full - x0) * scale))
            py = int(round((py_full - y0) * scale))
            cv2.circle(vis, (px, py), 10, (0, 0, 0), -1)
            cv2.circle(vis, (px, py), 10, (60, 255, 90), 2)
            lbl = str(idx)
            ox = -4 if len(lbl) == 1 else -8
            cv2.putText(vis, lbl, (px + ox, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (120, 255, 140), 1)

    return vis


_CLUE_DISPLAY_KWS = (
    "order", "code", "symbol", "hint", "clue", "pattern", "number", "strange",
    "screen", "monitor", "note", "recipe", "password", "cipher", "combination",
    "sign", "map", "blueprint", "clock", "roman", "formula", "diary", "diagram",
    "lit", "sequence", "poster", "chart", "tablet", "board", "painting", "book",
    "record", "date", "dates", "document", "file", "folder", "portrait", "plaque",
    "calendar", "photo", "photograph", "letter", "page", "paper", "label", "year",
)
_PUZZLE_PANEL_KWS = (
    "puzzle", "keypad", "lock", "safe", "code", "dial", "panel", "switch",
    "grid", "button", "combination", "radio", "cipher", "pin", "padlock", "mechanism",
)


def _extract_modal_clue_text(
    bgr: np.ndarray,
    modal_box: Optional[Tuple[int, int, int, int]] = None,
) -> str:
    """Extract printed codes, dates, or readable text inside a clue modal via 0-API local WinRT OCR."""
    if modal_box is None or bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3:
        return ""
    h, w = bgr.shape[:2]
    mx, my, mw, mh = modal_box
    x0, y0 = max(0, mx + 6), max(0, my + 6)
    x1, y1 = min(w, mx + mw - 6), min(h, my + mh - 6)
    if x1 - x0 < 60 or y1 - y0 < 60:
        return ""
    try:
        from perception.ocr import read_text
        raw = read_text(bgr[y0:y1, x0:x1], upscale=2)
    except Exception:
        return ""
    raw = re.sub(r"\s+", " ", raw).strip()
    if not raw:
        return ""
    has_code = bool(re.search(r"\b\d{3,6}\b", raw))
    words = re.findall(r"[A-Za-z]{3,}", raw)
    if not (has_code or len(words) >= 2):
        return ""
    return raw[:110]


def _encode_clue_snapshot(
    bgr: np.ndarray,
    modal_box: Optional[Tuple[int, int, int, int]] = None,
) -> str:
    """Encode a compact 480px JPEG snapshot of a clue scene for POMDP cross-scene retrieval."""
    h, w = bgr.shape[:2]
    if modal_box is not None:
        mx, my, mw, mh = modal_box
        x0, y0 = max(0, mx), max(0, my)
        x1, y1 = min(w, mx + mw), min(h, my + mh)
        crop = bgr[y0:y1, x0:x1]
    else:
        crop = bgr[int(0.06 * h):int(0.84 * h), :]
    if crop.size == 0 or crop.shape[0] < 30 or crop.shape[1] < 30:
        return ""
    tw = min(480, crop.shape[1])
    th = max(60, int(round(crop.shape[0] * (tw / crop.shape[1]))))
    small = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _is_clue_display_scene(cur_scene: VLMScene, top_text: str, observed_clues: List[str]) -> bool:
    if cur_scene.id == "S00" or not cur_scene.is_modal:
        return False
    tl = top_text.lower()
    if "solve the puzzle" in tl or "don't know the code" in tl:
        return False
    nl = cur_scene.name.lower()
    # Never save a puzzle/keypad/lock/intercom itself as a reference clue snapshot.
    if any(pk in nl for pk in ("puzzle", "keypad", "intercom", "padlock", "lock")):
        return False
    if any(kw in tl or kw in nl for kw in _CLUE_DISPLAY_KWS):
        return True
    if cur_scene.is_modal and observed_clues and "locked" not in tl and "key" not in tl:
        return True
    return False


def _is_puzzle_or_code_scene(cur_scene: VLMScene, bgr: np.ndarray) -> bool:
    from models.lockpick import _has_active_minigame_hud
    if _has_active_minigame_hud(bgr):
        return True
    if not cur_scene.is_modal or cur_scene.id == "S00":
        return False
    hay = (cur_scene.name + " " + " ".join(cur_scene.clues)).lower()
    return any(kw in hay for kw in _PUZZLE_PANEL_KWS)


def _select_clue_snapshots(
    st: VLMSession,
    cur_scene: VLMScene,
    max_n: int = 2,
) -> List[VLMScene]:
    """Select up to max_n previously visited visual clue scenes (excluding current scene and puzzles)."""
    scored: List[Tuple[int, str, VLMScene]] = []
    for s in st.scenes.values():
        if s.id == cur_scene.id or not s.clue_b64:
            continue
        nl = s.name.lower()
        if any(pk in nl for pk in ("puzzle", "keypad", "intercom", "padlock")):
            continue
        hay = (s.name + " " + " ".join(s.clues)).lower()
        if "solve the puzzle" in hay or "don't know the code" in hay:
            continue
        score = sum(3 for kw in ("order", "lit", "screen", "monitor", "pattern", "note", "recipe", "blueprint", "diagram", "symbol") if kw in hay)
        score += sum(1 for kw in _CLUE_DISPLAY_KWS if kw in hay)
        if s.is_modal:
            score += 1
        scored.append((score, s.id, s))
    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return [t[2] for t in scored[:max_n]]


def _build_user_prompt(
    st: VLMSession,
    obs: dict,
    cur_scene: VLMScene,
    frontier: List[FrontierItem],
    is_modal: bool,
    extra_warning: str = "",
    tool_mode: bool = False,
    attached_clues: Optional[List[Tuple[int, str]]] = None,
    local_top_text: str = "",
    in_solve_hud: bool = False,
) -> str:
    inv_slots = [int(e["slot"]) for e in (obs.get("inventory") or []) if isinstance(e, dict) and "slot" in e]
    w_sz, h_sz = (obs.get("size") or [1600, 900])[:2]
    slot_pts = _slot_centers(obs, int(w_sz), int(h_sz))
    inv_desc = []
    for sl in inv_slots:
        if sl in st.verified_inv:
            nm_s = st.verified_inv[sl]
            if "(+)" in nm_s and sl in slot_pts:
                sx_n = int(round(slot_pts[sl][0] * 1000.0 / max(int(w_sz) - 1, 1)))
                sy_n = int(round(slot_pts[sl][1] * 1000.0 / max(int(h_sz) - 1, 1)))
                inv_desc.append(f"S{sl}={nm_s} [verified, tap ({sx_n},{sy_n}) to open assembly]")
            else:
                inv_desc.append(f"S{sl}={nm_s} [verified]")
        elif sl in st.inv_names:
            inv_desc.append(f"S{sl}={st.inv_names[sl]}")
        else:
            inv_desc.append(f"S{sl}=inspect visually in bar")
    inv_str = ", ".join(inv_desc) or "empty"

    scene_list = [f"{s.id}({s.name or '?'}, visits={s.visits})" for s in list(st.scenes.values())[-14:]]

    portal_lines = []
    unexplored_rooms = []
    for dst_id, plist in cur_scene.portals.items():
        if not plist:
            continue
        px, py = plist[0]
        dst = st.scenes.get(dst_id)
        dname = dst.name if dst and dst.name else "?"
        if dst and not dst.is_modal:
            rem_cnt = _scene_unexplored_count(dst)
            if rem_cnt > 0:
                status = f"CONNECTED ROOM — navigable ({rem_cnt} UNEXPLORED OBJECTS!)"
                unexplored_rooms.append(f"tap ({px},{py}) -> {dst_id} ({dname}, {rem_cnt} unexplored objects)")
            else:
                status = "CONNECTED ROOM — navigable"
        elif _is_portal_exhausted(st, dst):
            status = "CLOSE-UP EXHAUSTED — DO NOT RE-ENTER YET"
        else:
            status = "CLOSE-UP open"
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
    dead_comb_str = ", ".join(f"S{a}+S{b}" for a, b in st.dead_combines[-15:]) or "none"
    clues_str = "; ".join(st.clues[-12:]) or "none yet"
    hist_lines = [f"- [{h.get('scene')}] {h.get('summary')} -> {h.get('outcome')}" for h in st.history[-10:]]
    hist_str = "\n".join(hist_lines) or "none (first turn)"

    view_type = "FRAMED CLOSE-UP MODAL (zoomed image #2 attached)" if is_modal else "MAIN ROOM VIEW"
    top_ocr_line = f"GROUND-TRUTH TOP NARRATION (LOCAL OCR): {local_top_text!r}\n" if local_top_text else ""
    prompt = (
        f"CURRENT SCENE: {cur_scene.id} ({cur_scene.name or 'new'}) | {view_type} | visits={cur_scene.visits}\n"
        f"{top_ocr_line}"
        f"DISCOVERED SCENES: {', '.join(scene_list)}\n"
        f"INVENTORY: {inv_str}\n"
        f"UNEXPLORED ROOM OBJECTS (GREEN [k]): {frontier_str}\n"
        f"KNOWN PORTALS FROM {cur_scene.id}:\n{portal_str}\n"
        f"OTHER SCENES & VERIFIED CLUES:\n{other_clues_str}\n"
        f"GLOBAL VERIFIED CLUES: {clues_str}\n"
        f"RECENT ACTIONS & OUTCOMES:\n{hist_str}\n"
        f"RED 'X' DEAD TAPS IN {cur_scene.id} (DO NOT REPEAT): {dead_str}\n"
        f"FAILED ITEM USES IN {cur_scene.id} (DO NOT REPEAT): {dead_use_str}\n"
        f"FAILED ITEM COMBINES (DO NOT REPEAT): {dead_comb_str}\n"
    )
    if st.item_consumed_alert:
        prompt += (
            "STRATEGY HINT: Your inventory item was JUST CONSUMED! Immediately interact with what was revealed/unlocked!\n"
        )
    elif "(+)" in cur_scene.name or "inventory" in cur_scene.name.lower():
        prompt += (
            "INVENTORY ITEM ASSEMBLY VIEW: You opened an inspectable (+) inventory item! "
            "Put the exact visual name of this floating item (e.g. 'Axe blade', 'Bucket', 'Flashlight', 'Potion recipe') in scene_name! "
            "Check if ANY OTHER item in your inventory can be combined/assembled onto this item via action_type='use_item' "
            "(e.g. rope onto hook, handle onto tool head, battery onto flashlight, tool onto clasp/screw) directly onto the floating item's (x, y) coordinates! "
            "DO NOT use combine_items here (bar-to-bar combine does not assemble floating (+) views) — use action_type='use_item' onto the floating object, tap its movable parts, or back out if nothing matches yet.\n"
        )
    elif unexplored_rooms and (tool_mode or not frontier):
        prompt += (
            "MULTI-ROOM PRIORITY: You already checked the bare-hand objects in THIS room, "
            "but CONNECTED ROOM(S) still have unexplored objects: " + "; ".join(unexplored_rooms) + "!\n"
            "Unless you have a clear immediate tool match or item combination right here, "
            "TAP the connected room passage to explore those new objects FIRST!\n"
        )
    elif tool_mode and inv_slots:
        untried_scenes = []
        for s in st.scenes.values():
            tried_s = {u[0] for u in s.dead_uses}
            missing = [f"S{sl}({st.inv_names.get(sl, '?')})" for sl in inv_slots if sl not in tried_s]
            if missing and not _is_portal_exhausted(st, s):
                untried_scenes.append(f"{s.id}({s.name or '?'}): untried {', '.join(missing)}")
        ut_str = "; ".join(untried_scenes[:8]) or "current room obstacles"
        comb_hint = (
            " ALSO CHECK INVENTORY COMBINATIONS: if TWO held items obviously combine (e.g. rope+hook, stick+cloth, battery+device, handle+tool head), try action_type='combine_items'!"
            if len(inv_slots) >= 2 else ""
        )
        prompt += (
            "STRATEGIC TOOL-MATCHING MODE (ALL BARE-HAND ROOM OBJECTS ALREADY CHECKED!):\n"
            f"- Held tools: {inv_str}\n"
            f"- Scenes with untried tool pairs: {ut_str}\n"
            "- Look VERY carefully at the screenshot AND other scenes: apply a matching tool via action_type='use_item' "
            "directly onto visible obstacles in this room (e.g. cobwebs in corners/walls -> broom/broomstick; tied sacks/bags/ropes/pillows -> knife/dagger/scissors; "
            "high hanging items -> broomstick/hook; dark alcoves/holders -> candle/match; rusty blade -> repaired grindstone; locked drawers/doors/hatches -> key), "
            f"OR tap an open portal FIRST to enter a close-up and use a tool inside it!{comb_hint}\n"
            "- IMPORTANT: To use a tool INSIDE a cabinet/box/fireplace/chest/grindstone close-up, TAP the portal FIRST, then use_item directly onto the wheel/lock/target! "
            "To assemble a '(+)' inventory item with another tool, tap the '(+)' item slot FIRST to open its assembly zoom, then use_item onto it!\n"
        )
    elif st.new_item_alert and inv_slots:
        prompt += (
            f"NEW ITEM PRIORITY ALERT: You JUST acquired a NEW item! Held inventory: {inv_str}.\n"
            "Check KNOWN PORTALS & OTHER SCENES' CLUES FIRST: if ANY known lock/keyhole/door/cabinet/socket/mechanism "
            "matches one of your held items (e.g. a Key -> known keyhole/locked cabinet/hatch; Gem/Eye -> missing socket; "
            "Tool -> matching obstacle), IMMEDIATELY tap that portal and use_item BEFORE continuing general room sweep!\n"
        )
    elif is_modal and frontier:
        prompt += (
            "STRATEGY HINT: Thoroughly inspect the UNEXPLORED CLOSE-UP OBJECTS (GREEN [1]..[K]) on zoomed image #2 "
            "(especially folded papers/cloths, tiny nails/pins/keys on shelves, tied bundles/ropes, handles, latches, and loose items) BEFORE backing out! "
            "CRITICAL: To tap any GREEN [k] object, copy its EXACT (x, y) coordinates from UNEXPLORED ROOM OBJECTS above (already full-screen 0..1000)! "
            "If the narration or visual clearly shows a missing part/obstacle matching a held item (e.g. Handle -> grindstone/lever/door, Key -> lock, Knife -> rope/sack), use_item immediately!\n"
        )
    elif not is_modal and frontier:
        prompt += (
            "STRATEGY HINT: Pick an UNEXPLORED ROOM OBJECT from GREEN [1]..[K] (doors, drawers, cabinets, sacks, cobwebs, bottles, shelves, boxes) "
            "and put 2 MORE unchecked GREEN objects in backup_taps so we sweep the whole room fast!\n"
        )
    if in_solve_hud:
        prompt += (
            "ACTIVE 'SOLVE THE PUZZLE' BOARD MODE:\n"
            "- You are inside ONE interactive minigame panel (do NOT treat controls, sliders, arrows, dials, or tiles as room portals!).\n"
            "- Read any goal/rule/equation/target on screen carefully, check how your previous tap moved or toggled the board, and systematically adjust the interactive controls (arrows, dials, switches, tiles) toward the exact goal condition!\n"
        )
    if attached_clues:
        clue_imgs_desc = "; ".join(f"Image #{idx}: {desc}" for idx, desc in attached_clues)
        prompt += (
            "VISUAL CLUE MEMORY ATTACHED (CROSS-SCENE RETRIEVAL):\n"
            f"- {clue_imgs_desc}\n"
            "- Compare Image #2 (CURRENT puzzle state) vs the saved CLUE image(s) (TARGET state) CELL BY CELL!\n"
            "- For any lit/unlit grid (e.g. 3x3 monitors -> 3x3 LED buttons): explicitly list in reasoning which cells are CURRENTLY lit in Image #2 vs TARGET lit in the clue image, then tap ONE mismatched cell (turn ON a missing target cell OR turn OFF an extra wrong cell) — NEVER tap a cell that ALREADY matches!\n"
            "- Also check if a small lock/card-slot/keyhole on the panel needs a held inventory tool via action_type='use_item'!\n"
        )
    if extra_warning:
        prompt += f"IMPORTANT CORRECTION: {extra_warning}\n"
    prompt += "Read the top white text carefully and return the best next JSON action."
    return prompt


def _parse_json_lenient(text: str) -> dict:
    """Parse JSON robustly even if wrapped in markdown fences, missing a trailing '}', or having trailing text."""
    clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.S).strip()
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        pass
    start = clean.find("{")
    if start >= 0:
        cand = clean[start:]
        try:
            obj, _ = json.JSONDecoder().raw_decode(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        cand = re.sub(r",\s*([}\]])", r"\1", cand)
        diff = cand.count("{") - cand.count("}")
        if diff > 0:
            cand = cand + ("}" * diff)
        try:
            obj, _ = json.JSONDecoder().raw_decode(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            end = cand.rfind("}")
            if end > 0:
                return json.loads(cand[:end + 1])
    return json.loads(clean)


def _gemini_request(
    api_key: str,
    model: str,
    thinking_cfg: Optional[dict],
    images_b64: List[str],
    prompt: str,
    system_prompt: Optional[str] = _SYSTEM_PROMPT,
    max_tokens: int = 750,
    timeout: float = 28.0,
) -> dict:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )
    is_gemma = model.startswith("gemma")
    needs_wide_tokens = is_gemma or "hydrogen" in model or "preview" in model
    user_text = f"{system_prompt}\n\n{prompt}" if (is_gemma and system_prompt) else prompt
    parts: List[dict] = [{"text": user_text}]
    for b64 in images_b64:
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64}})

    gen_cfg: dict = {
        "temperature": 0.1,
        "maxOutputTokens": max(max_tokens, 1600) if needs_wide_tokens else max_tokens,
    }
    if not is_gemma:
        gen_cfg["responseMimeType"] = "application/json"
    if thinking_cfg:
        gen_cfg["thinkingConfig"] = thinking_cfg

    body: dict = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": gen_cfg,
    }
    if system_prompt and not is_gemma:
        body["system_instruction"] = {"parts": [{"text": system_prompt}]}

    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    last_ts = _LAST_CALL_BY_MODEL.get(model, 0.0)
    base_gap = _MIN_CALL_INTERVAL if model in _FAST_MODELS else _PLANNER_MIN_INTERVAL
    min_gap = max(base_gap, _MODEL_MIN_GAP.get(model, 0.0))
    wait = min_gap - (time.monotonic() - last_ts)
    if wait > 0:
        time.sleep(wait)
    _LAST_CALL_BY_MODEL[model] = time.monotonic()

    eff_timeout = (
        max(timeout, 25.0) if model == "gemma-4-26b-a4b-it"
        else (max(timeout, 30.0) if is_gemma else timeout)
    )
    from evaluation import metrics
    from time import perf_counter
    guard = getattr(metrics.current(), "focus_guard", None)
    if guard and not guard.cloud_ready():
        raise RuntimeError("Focus changed")
    started = perf_counter()
    raw = None
    error = ""
    code = None
    try:
        with urllib.request.urlopen(req, timeout=eff_timeout) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
            code = getattr(resp, "status", None)
    except Exception as exc:
        code = getattr(exc, "code", None)
        error = "timeout" if isinstance(getattr(exc,"reason",exc), TimeoutError) else type(exc).__name__
        raise
    finally:
        usage = raw.get("usageMetadata") or {} if isinstance(raw, dict) else {}
        metrics.emit("Gemini", model=model, request_ms=metrics.ms(started),
                     response_received=isinstance(raw, dict), http_status=code, error=error,
                     cached_tokens=usage.get("cachedContentTokenCount"),
                     candidates_present=bool(raw.get("candidates")) if isinstance(raw,dict) else False,
                     prompt_tokens=usage.get("promptTokenCount"),
                     output_tokens=usage.get("candidatesTokenCount"),
                     total_tokens=usage.get("totalTokenCount"))
    candidates = raw.get("candidates") or []
    if not candidates:
        raise RuntimeError("Empty Gemini candidates")
    resp_parts = candidates[0].get("content", {}).get("parts") or []
    text = "".join(str(p.get("text", "")) for p in resp_parts if not p.get("thought")).strip()
    return _parse_json_lenient(text)


def _active_model_chain(primary: str) -> List[Tuple[str, Optional[dict]]]:
    now = time.monotonic()
    base_chain = _FAST_CHAIN if primary in _FAST_MODELS else _PLANNER_CHAIN
    ordered: List[Tuple[str, Optional[dict]]] = []
    primary_tc = next((tc for m, tc in base_chain if m == primary), None)
    ordered.append((primary, primary_tc))
    for m, tc in base_chain:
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
    timeout: float = 28.0,
) -> dict:
    """Call Gemini with graduated 429 cooldown, RPM wait recovery, and multi-tier failover."""
    global _LAST_USED_MODEL
    from evaluation import metrics
    previous_model = None
    images = [jpeg_b64] + list(extra_images or [])
    if getattr(metrics.current(), "gallery", None):
        from evaluation.presentation import capture
        capture(metrics.current(), "images", images)
    last_err: Optional[Exception] = None
    guard = getattr(metrics.current(), "focus_guard", None)
    for round_idx in range(2):
        if guard and not guard.cloud_ready():
            raise RuntimeError("Focus changed")
        chain = _active_model_chain(model)
        now = time.monotonic()
        # If every model is currently on cooldown and one recovers soon, sleep cleanly instead of hammering 429s!
        if all(_MODEL_COOLDOWN.get(m, 0.0) > now for m, _ in chain):
            soonest = min(_MODEL_COOLDOWN.get(m, 0.0) - now for m, _ in chain)
            if 0.0 < soonest <= 65.0:
                print(f"[VLM-WAIT] all models on RPM cooldown; sleeping {soonest + 1.0:.1f}s", file=sys.stderr, flush=True)
                time.sleep(soonest + 1.0)
                chain = _active_model_chain(model)
        for m_name, tc in chain:
            max_tries = 1 if m_name.startswith("gemma") else 2
            for attempt in range(max_tries):
                if guard and not guard.cloud_ready():
                    raise RuntimeError("Focus changed")
                try:
                    if previous_model and previous_model != m_name:
                        metrics.emit("Fallbacks", source=previous_model, destination=m_name)
                    previous_model = m_name
                    res = _gemini_request(
                        api_key, m_name, tc, images, prompt,
                        system_prompt=system_prompt, max_tokens=max_tokens, timeout=timeout,
                    )
                    _LAST_USED_MODEL = m_name
                    _MODEL_429_STREAK[m_name] = 0
                    return res
                except urllib.error.HTTPError as e:
                    last_err = e
                    if e.code == 429:
                        err_body = ""
                        try:
                            err_body = e.read().decode("utf-8", errors="ignore")
                        except Exception:
                            pass
                        streak = _MODEL_429_STREAK.get(m_name, 0) + 1
                        _MODEL_429_STREAK[m_name] = streak
                        is_daily = ("PerDay" in err_body) or ("RequestsPerDay" in err_body)
                        is_rpm = ("PerMinute" in err_body) or ("RequestsPerMinute" in err_body)
                        m_delay = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s?"', err_body)
                        if is_daily and not is_rpm:
                            cd = 1800.0
                        elif is_rpm or m_delay:
                            # Per-minute quota (e.g. 5 RPM free tier): pace cleanly, never 30-min lockout!
                            _MODEL_MIN_GAP[m_name] = max(_MODEL_MIN_GAP.get(m_name, 0.0), 13.0)
                            parsed = float(m_delay.group(1)) + 1.5 if m_delay else 25.0
                            cd = float(np.clip(parsed, 12.0, 62.0))
                        else:
                            cd = 35.0 if streak == 1 else (120.0 if streak == 2 else 1800.0)
                        _MODEL_COOLDOWN[m_name] = time.monotonic() + cd
                        tag_429 = "RPD" if is_daily and not is_rpm else ("RPM" if is_rpm or m_delay else "429")
                        print(f"[VLM-MODEL] {m_name} -> HTTP 429/{tag_429} (cooldown {int(cd)}s)", file=sys.stderr, flush=True)
                        break
                    if e.code in (500, 502, 503, 504):
                        if attempt < max_tries - 1:
                            time.sleep(1.5 * (attempt + 1))
                            continue
                        cd503 = 5.0 if m_name.startswith("gemma") else 30.0
                        _MODEL_COOLDOWN[m_name] = time.monotonic() + cd503
                        print(f"[VLM-MODEL] {m_name} -> HTTP {e.code} (cooldown {int(cd503)}s)", file=sys.stderr, flush=True)
                        break
                    raise
                except Exception as e:
                    last_err = e
                    if attempt < max_tries - 1:
                        time.sleep(0.8)
                        continue
                    cd_err = 12.0 if m_name.startswith("gemma") else 60.0
                    _MODEL_COOLDOWN[m_name] = time.monotonic() + cd_err
                    print(f"[VLM-MODEL] {m_name} -> {type(e).__name__}: {e} (cooldown {int(cd_err)}s)", file=sys.stderr, flush=True)
                    break
        if round_idx == 0 and (
            (isinstance(last_err, urllib.error.HTTPError) and last_err.code in (429, 503))
            or isinstance(last_err, (TimeoutError, OSError))
        ):
            continue
        break
    raise RuntimeError(f"All Gemini models failed: {last_err}")


def _read_local_top_narration(bgr: np.ndarray) -> str:
    """Read top narration text locally via Windows WinRT OCR (~15 ms, 0 API calls)."""
    try:
        from perception.ocr import read_top_narration
        return read_top_narration(bgr)
    except Exception:
        return ""


def _read_tooltip_name(api_key: str, bgr: np.ndarray, w: int, h: int) -> str:
    """Read the exact ground-truth item name from the tooltip banner above the inventory bar.

    Tries 0-API local WinRT OCR (~15 ms) first and falls back to fast VLM OCR if unavailable.
    """
    try:
        from perception.ocr import read_tooltip
        local_tt = read_tooltip(bgr)
        if local_tt:
            return local_tt[:36]
    except Exception:
        pass
    y0, y1 = int(0.72 * h), int(0.90 * h)
    x0, x1 = int(0.18 * w), int(0.82 * w)
    crop = bgr[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
    if crop.size == 0 or crop.shape[0] < 20 or crop.shape[1] < 40:
        return ""
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 86])
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    fast_m = _get_config("TRICKY_FAST_MODEL", _FAST_MODEL)
    try:
        res = _call_gemini(
            api_key, fast_m, b64, _TOOLTIP_PROMPT,
            system_prompt=None, max_tokens=80, timeout=12.0,
        )
        if isinstance(res, dict):
            return str(res.get("item_name", "")).strip()[:36]
    except Exception:
        pass
    return ""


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
        err_s = str(exc)
        if any(tok in err_s for tok in ("429", "503", "502", "504", "timed out", "Timeout")):
            global _CLOUD_BACKOFF_UNTIL
            _CLOUD_BACKOFF_UNTIL = time.monotonic() + 35.0
        print(f"[VLM-SCAN {cur_scene.id}] scan skipped: {exc}", file=sys.stderr, flush=True)
        return
    cur_scene.frontier_scanned = True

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
        if any(abs(nx - ex) <= 30 and abs(ny - ey) <= 30 for _, ex, ey in items):
            continue
        items.append((nm, nx, ny))
        if len(items) >= 24:
            break

    cur_scene.frontier = items
    print(
        f"[VLM-SCAN {cur_scene.id}:{cur_scene.name}] mapped {len(items)} semantic objects: "
        + ", ".join(f"{nm}({x},{y})" for nm, x, y in items[:8]),
        file=sys.stderr,
        flush=True,
    )
    _save_memory(st)


def _rescan_room_frontier(
    api_key: str,
    model: str,
    st: VLMSession,
    cur_scene: VLMScene,
    bgr: np.ndarray,
    w: int,
    h: int,
) -> None:
    """Targeted deep-scan finding subtle/missed room objects far from already-checked portals and dead taps."""
    cur_scene.frontier_rescans += 1
    annotated = _annotate_frame(st, bgr, cur_scene, [])
    ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        return
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    try:
        res = _call_gemini(
            api_key, model, b64, _RESCAN_PROMPT,
            system_prompt=None, max_tokens=800, timeout=18.0,
        )
    except Exception as exc:
        err_s = str(exc)
        if any(tok in err_s for tok in ("429", "503", "502", "504", "timed out", "Timeout")):
            global _CLOUD_BACKOFF_UNTIL
            _CLOUD_BACKOFF_UNTIL = time.monotonic() + 35.0
        print(f"[VLM-RESCAN {cur_scene.id}] rescan skipped: {exc}", file=sys.stderr, flush=True)
        return

    objs = res if isinstance(res, list) else (res.get("objects") or [] if isinstance(res, dict) else [])
    portal_pts = _all_portal_points(cur_scene)
    added: List[FrontierItem] = []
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
        if any(abs(nx - dx) <= 30 and abs(ny - dy) <= 30 for dx, dy in cur_scene.dead_pts):
            continue
        if any(abs(nx - ptx) <= 45 and abs(ny - pty) <= 45 for ptx, pty in portal_pts):
            continue
        if any(abs(nx - ex) <= 30 and abs(ny - ey) <= 30 for _, ex, ey in cur_scene.frontier + added):
            continue
        added.append((nm, nx, ny))
        if len(added) >= 12:
            break

    cur_scene.frontier.extend(added)
    st.tool_phase_dry = 0
    print(
        f"[VLM-RESCAN {cur_scene.id}:{cur_scene.name}] pass #{cur_scene.frontier_rescans} found {len(added)} new targets: "
        + ", ".join(f"{nm}({x},{y})" for nm, x, y in added[:8]),
        file=sys.stderr,
        flush=True,
    )
    _save_memory(st)


def _scan_closeup_frontier(
    api_key: str,
    model: str,
    st: VLMSession,
    cur_scene: VLMScene,
    bgr: np.ndarray,
    modal_box: Tuple[int, int, int, int],
    w: int,
    h: int,
) -> None:
    """One-shot semantic object scan inside a framed close-up using native 0..1000 crop coordinates,
    then analytically transformed to exact full-screen 0..1000 coordinates."""
    mx, my, mw, mh = modal_box
    pad_x, pad_y = int(0.03 * mw), int(0.03 * mh)
    x0, y0 = max(0, mx - pad_x), max(0, my - pad_y)
    x1, y1 = min(w, mx + mw + pad_x), min(h, my + mh + pad_y)
    crop = bgr[y0:y1, x0:x1]
    if crop.size == 0 or crop.shape[1] < 60 or crop.shape[0] < 60:
        return
    target_w = 768
    scale = target_w / crop.shape[1]
    nh = max(100, int(round(crop.shape[0] * scale)))
    vis = cv2.resize(crop, (target_w, nh), interpolation=cv2.INTER_CUBIC)
    # Draw native 0..1000 crop-space grid (matches Gemini's native 0..1000 grounding with zero drift!).
    ov = vis.copy()
    for step in range(100, 1000, 100):
        gx = int(round(step * target_w / 1000.0))
        gy = int(round(step * nh / 1000.0))
        cv2.line(ov, (gx, 0), (gx, nh - 1), (0, 255, 255), 1)
        cv2.line(ov, (0, gy), (target_w - 1, gy), (0, 255, 255), 1)
    vis = cv2.addWeighted(ov, 0.22, vis, 0.78, 0)
    for step in range(100, 1000, 100):
        gx = int(round(step * target_w / 1000.0))
        gy = int(round(step * nh / 1000.0))
        cv2.putText(vis, str(step), (gx + 2, nh - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 0), 2)
        cv2.putText(vis, str(step), (gx + 2, nh - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 255, 255), 1)
        cv2.putText(vis, str(step), (3, gy - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 0), 2)
        cv2.putText(vis, str(step), (3, gy - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 255, 255), 1)

    ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 84])
    if not ok:
        return
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    try:
        res = _call_gemini(
            api_key, model, b64, _CLOSEUP_SCAN_PROMPT,
            system_prompt=None, max_tokens=750, timeout=16.0,
        )
    except Exception as exc:
        err_s = str(exc)
        if any(tok in err_s for tok in ("429", "503", "502", "504", "timed out", "Timeout")):
            global _CLOUD_BACKOFF_UNTIL
            _CLOUD_BACKOFF_UNTIL = time.monotonic() + 35.0
        print(f"[VLM-CSCAN {cur_scene.id}] closeup scan skipped: {exc}", file=sys.stderr, flush=True)
        return
    cur_scene.frontier_scanned = True

    if isinstance(res, list):
        objs, sname = res, ""
    elif isinstance(res, dict):
        objs = res.get("objects") or []
        sname = str(res.get("scene_name", "")).strip()
    else:
        return

    if sname and not cur_scene.name:
        cur_scene.name = sname

    cw, ch = max(1, x1 - x0), max(1, y1 - y0)
    items: List[FrontierItem] = []
    for o in objs:
        if not isinstance(o, dict):
            continue
        try:
            nm = str(o.get("name", "item")).strip()[:28]
            cx_n, cy_n = int(o.get("x", -1)), int(o.get("y", -1))
        except (TypeError, ValueError):
            continue
        if not (10 <= cx_n <= 990 and 10 <= cy_n <= 990):
            continue
        # Analytically map native 0..1000 crop coordinates -> exact full-screen 0..1000 coordinates!
        px_full = x0 + (cx_n / 1000.0) * cw
        py_full = y0 + (cy_n / 1000.0) * ch
        nx = int(np.clip(round(px_full * 1000.0 / max(w - 1, 1)), 10, 990))
        ny = int(np.clip(round(py_full * 1000.0 / max(h - 1, 1)), 70, 845))
        px, py = _norm_to_px(nx, ny, w, h)
        if _in_forbidden_hud(px, py, w, h):
            continue
        if any(abs(nx - ex) <= 22 and abs(ny - ey) <= 22 for _, ex, ey in items):
            continue
        items.append((nm, nx, ny))
        if len(items) >= 14:
            break

    cur_scene.frontier = items
    print(
        f"[VLM-CSCAN {cur_scene.id}:{cur_scene.name}] mapped {len(items)} close-up objects: "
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


def _modal_change_ratio(
    before: Optional[np.ndarray],
    after: np.ndarray,
    modal_box: Optional[Tuple[int, int, int, int]],
    prev_xy: Optional[List[int]],
) -> float:
    """Fraction of pixels changed > 20 strictly inside a close-up modal, excluding the cursor sprite."""
    if before is None or modal_box is None or before.shape != after.shape:
        return 0.0
    mx, my, mw, mh = modal_box
    x0, y0 = max(0, mx + 6), max(0, my + 6)
    x1, y1 = min(after.shape[1], mx + mw - 6), min(after.shape[0], my + mh - 6)
    if x1 - x0 < 30 or y1 - y0 < 30:
        return 0.0
    g1 = cv2.cvtColor(before[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.int16)
    g2 = cv2.cvtColor(after[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.int16)
    changed = np.abs(g1 - g2) > 20
    mask = np.ones(changed.shape, dtype=bool)
    if prev_xy and len(prev_xy) == 2:
        cx, cy = int(prev_xy[0]) - x0, int(prev_xy[1]) - y0
        cx0, cx1 = max(0, cx - 25), min(changed.shape[1], cx + 80)
        cy0, cy1 = max(0, cy - 25), min(changed.shape[0], cy + 80)
        if cx1 > cx0 and cy1 > cy0:
            mask[cy0:cy1, cx0:cx1] = False
    return float(changed[mask].mean()) if mask.any() else 0.0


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
    "unlikely to be of any",
    "anyuse in this situation",
    "some other item is needed",
    "more items are needed",
    "doesn't fit here",
    "won't work here",
    "not usable here",
)

_INACTIVE_PHRASES = (
    "currently inactive",
    "is inactive",
    "it's locked",
    "is locked",
    "without electricity",
    "nothing to do here",
    "need a key",
    "don't know the code",
    "don't know the order",
    "faster to find it",
    "find it somewhere",
)


def _is_item_rejection_text(text: str) -> bool:
    low = text.lower()
    return any(p in low for p in _REJECTION_PHRASES)


def _is_inactive_scene_text(text: str) -> bool:
    low = text.lower()
    return any(p in low for p in _INACTIVE_PHRASES)


def _clear_progress_locks(st: VLMSession, target_scene: Optional[VLMScene] = None) -> None:
    for s in st.scenes.values():
        s.dead_pts.clear()
        s.dead_uses.clear()
        s.exhausted_at_inv = None
    if target_scene is not None:
        target_scene.clues.clear()


def _shift_inv_names_after_consume(st: VLMSession, consumed_slot: Optional[int]) -> None:
    st.dead_combines.clear()
    if consumed_slot is None:
        return
    def _shift(d: Dict[int, str]) -> Dict[int, str]:
        out: Dict[int, str] = {}
        for k, v in sorted(d.items()):
            if k < consumed_slot:
                out[k] = v
            elif k > consumed_slot:
                out[k - 1] = v
        return out
    st.inv_names = _shift(st.inv_names)
    st.verified_inv = _shift(st.verified_inv)
    st.slot_hashes = _shift(st.slot_hashes)
    st.inspected_slots = set(st.verified_inv.keys())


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
    modal_box: Optional[Tuple[int, int, int, int]] = None,
    scene_is_new: bool = False,
) -> None:
    prev = obs.get("previous")
    meta = st.last_meta
    st.last_meta = None
    if not isinstance(prev, dict) or meta is None:
        st.pending_step2 = None
        st.macro_queue.clear()
        return
    if ((prev.get("action") or {}).get("op") == "wait"
            or not str(prev.get("policy", "")).endswith("vlm_agent:decide")):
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
        st.scene_dry_streak = 0
        is_hub = (cur_scene.id == "S00") or (not cur_scene.is_modal and len(cur_scene.portals) >= 2)
        if not is_hub:
            if not st.modal_stack or st.modal_stack[-1] != cur_scene.id:
                st.modal_stack.append(cur_scene.id)
                st.modal_stack = st.modal_stack[-6:]
        elif kind != "back":
            st.modal_stack.clear()

    if kind == "select_slot":
        if scene_changed:
            st.pending_step2 = None
            st.held_slot_pt = None
            st.held_slot_idx = None
            # Only tag a slot as (+) if clicking it from a NON-modal room opened a brand-new (+) assembly view!
            if not obs.get("simulated") and (prev_scene is None or not prev_scene.is_modal):
                cur_scene.is_modal = True
                sl_s = meta.get("slot")
                if sl_s is not None:
                    sl_idx = int(sl_s)
                    if sl_idx in st.verified_inv and "(+)" not in st.verified_inv[sl_idx]:
                        st.verified_inv[sl_idx] = f"{st.verified_inv[sl_idx]} (+)"
                        st.inv_names[sl_idx] = st.verified_inv[sl_idx]
                    elif sl_idx in st.inv_names and "(+)" not in st.inv_names[sl_idx]:
                        st.inv_names[sl_idx] = f"{st.inv_names[sl_idx]} (+)"
                    if "(+)" not in cur_scene.name:
                        cur_scene.name = f"{cur_scene.name or f'item_S{sl_idx}'} (+)"
        return
    if kind == "inspect_lift":
        sl_i = meta.get("slot")
        if sl_i is not None:
            st.inspected_slots.add(int(sl_i))
        if scene_changed:
            # Tapping an inventory item with a '+' badge opens an inspectable item-assembly close-up!
            st.pending_step2 = None
            cur_scene.is_modal = True
            if sl_i is not None:
                sl_idx = int(sl_i)
                base_nm = cur_scene.name.replace("(+)", "").strip()
                lbl = f"{base_nm} (+)" if base_nm else f"inspectable_S{sl_idx} (+)"
                st.inv_names[sl_idx] = lbl
                st.verified_inv[sl_idx] = lbl
                st.slot_hashes.pop(sl_idx, None)
                if "(+)" not in cur_scene.name:
                    cur_scene.name = f"{base_nm or f'item_S{sl_idx}'} (+)"
                print(f"[VLM-INV] S{sl_idx} is inspectable (+) item -> {lbl!r}", file=sys.stderr, flush=True)
                _save_memory(st)
        return
    if kind in ("drop_item", "inspect_read"):
        st.held_slot_pt = None
        st.held_slot_idx = None
        _save_memory(st)
        return

    cursor_on_bar = _near_inventory_bar(prev_xy, w, h)
    inv_grew = (not cursor_on_bar) and cur_inv_count > st.last_inv_count
    inv_shrank = cur_inv_count < st.last_inv_count
    from models.lockpick import _has_active_minigame_hud
    in_solve_puz = (not obs.get("simulated")) and _has_active_minigame_hud(bgr)
    body_ch = _body_change_ratio(st.prev_bgr, bgr)
    eff_change = body_ch if body_ch is not None else change
    modal_ch = _modal_change_ratio(st.prev_bgr, bgr, modal_box, prev_xy) if (modal_box is not None and not scene_changed) else 0.0
    local_progressed = eff_change >= 0.022 or modal_ch >= (0.002 if in_solve_puz else 0.016)

    if kind == "use_item":
        st.macro_queue.clear()
        st.just_backed_from = None
        before, first = st.pre_use_bgr, st.check_frame
        st.pre_use_bgr = st.check_frame = None
        st.last_use_scene = cur_scene.id
        st.last_use_slot = meta.get("slot")
        st.last_use_norm_pt = tuple(meta["norm_pt"]) if meta.get("norm_pt") is not None else None
        has_banner = (not obs.get("simulated")) and (
            _has_top_narration(bgr) or bool(_read_local_top_narration(bgr))
        )
        occ_now = {int(e["slot"]) for e in (obs.get("inventory") or []) if isinstance(e, dict) and "slot" in e}
        used_sl = meta.get("slot")
        # Tricky Doors inventory invariant: if the used slot is empty while a higher-index slot
        # is still occupied, the bar did NOT shift left -> the item is STILL stuck on the cursor!
        still_held_on_cursor = (
            (not obs.get("simulated"))
            and (used_sl is not None)
            and (int(used_sl) not in occ_now)
            and any(k > int(used_sl) for k in occ_now)
        )
        from evaluation import metrics
        tool = st.verified_inv.get(used_sl) or st.inv_names.get(used_sl) or str(used_sl)
        target = meta.get("target") or str(meta.get("norm_pt"))
        expected = meta.get("expected_effect") or "a physical change to the target"
        def verify(old, new):
            prompt = (f"First crop before, second after using {tool} on {target}. "
                      f"Hypothesis only: {expected}. Independently compare the visible target. "
                      "Ignore cursor, held tool, animation and highlights. No inference from intent. "
                      'Return JSON {"effect":"confirmed|unchanged|uncertain","evidence":"visible difference"}.')
            return _call_gemini(get_api_key(), _get_config("TRICKY_FAST_MODEL", _FAST_MODEL),
                                old, prompt, extra_images=[new], system_prompt=None, max_tokens=180)
        if still_held_on_cursor or (has_banner and _is_item_rejection_text(_read_local_top_narration(bgr))):
            verdict, evidence = "no_effect", "item held or explicitly rejected"
        elif scene_changed:
            verdict, evidence = "uncertain", "scene transition"
        elif obs.get("simulated"):
            verdict, evidence = ("confirmed" if inv_shrank else "no_effect"), "simulation"
        else:
            verdict, evidence = tool_feedback.compare(before, first, bgr, prev_xy, verify)
        effective = verdict == "confirmed"
        metrics.emit("ToolChecks", scene=meta.get("scene"), tool=tool, target=target,
                     expected=expected, result=verdict, evidence=evidence)
        print(f"[VLM-CHECK] {tool} -> {target}: {verdict} ({evidence})", flush=True)
        if scene_changed and cur_scene.is_modal and not obs.get("simulated"):
            # Clicking a room portal while holding an item usually opens the close-up with the item STILL held!
            st.modal_dry_streak = 0
            st.scene_dry_streak = 0
            if scene_is_new:
                st.tool_phase_dry = 0
            elif meta.get("tool_mode"):
                st.tool_phase_dry += 1
            if prev_scene is not None and meta.get("norm_pt") is not None:
                _record_portal(prev_scene, cur_scene.id, (int(meta["norm_pt"][0]), int(meta["norm_pt"][1])))
            outcome = f"OPENED {cur_scene.id} (item still held — drop before acting)"
        elif effective:
            st.modal_dry_streak = 0
            st.scene_dry_streak = 0
            st.tool_phase_dry = 0
            st.held_slot_pt = None
            st.held_slot_idx = None
            st.new_item_alert = False
            st.item_consumed_alert = inv_shrank
            st.routes.clear()
            st.recovery.clear()
            st.tool_probes.clear()
            if prev_scene:
                prev_scene.frontier_scanned = False
            if inv_shrank and not has_banner:
                _shift_inv_names_after_consume(st, meta.get("slot"))
            _clear_progress_locks(st, prev_scene)
            outcome = f"CONFIRMED: {evidence}"
        else:
            st.modal_dry_streak += 1
            st.scene_dry_streak += 1
            if meta.get("tool_mode"):
                st.tool_phase_dry += 1
            if not inv_shrank and not still_held_on_cursor:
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
            cpair = meta.get("combine_pair")
            if isinstance(cpair, (list, tuple)) and len(cpair) == 2:
                pair = (min(int(cpair[0]), int(cpair[1])), max(int(cpair[0]), int(cpair[1])))
                if pair not in st.dead_combines:
                    st.dead_combines.append(pair)
            outcome = f"{verdict.upper()} ({evidence})"
    elif kind == "combine_items":
        st.macro_queue.clear()
        st.just_backed_from = None
        st.held_slot_pt = None
        st.held_slot_idx = None
        st.pre_use_bgr = None
        s1, s2 = meta.get("slot"), meta.get("slot2")
        if cur_inv_count != st.last_inv_count or (bool(obs.get("simulated")) and change >= 0.01):
            st.new_item_alert = True
            st.tool_phase_dry = 0
            st.dead_combines.clear()
            if cur_inv_count != st.last_inv_count:
                st.inv_names.clear()
                st.verified_inv.clear()
                st.slot_hashes.clear()
                st.inspected_slots.clear()
            for s in st.scenes.values():
                s.dead_uses.clear()
                s.exhausted_at_inv = None
            outcome = f"COMBINED (inv {st.last_inv_count}->{cur_inv_count}, ch={change:.3f})"
        elif scene_changed:
            # Tapping a (+) slot while holding another item only OPENS the (+) assembly view — NOT combined yet!
            cur_scene.is_modal = True
            if "(+)" not in cur_scene.name:
                cur_scene.name = f"{cur_scene.name or f'item_S{s2}'} (+)"
            if s1 is not None and s2 is not None and int(s1) != int(s2):
                pair = (min(int(s1), int(s2)), max(int(s1), int(s2)))
                if pair not in st.dead_combines:
                    st.dead_combines.append(pair)
            outcome = (
                f"OPENED {cur_scene.id} (+) ASSEMBLY VIEW (NOT COMBINED YET — "
                f"use_item S{s1} directly onto the floating item if compatible, or back out!)"
            )
        else:
            if meta.get("tool_mode"):
                st.tool_phase_dry += 1
            if s1 is not None and s2 is not None and int(s1) != int(s2):
                pair = (min(int(s1), int(s2)), max(int(s1), int(s2)))
                if pair not in st.dead_combines:
                    st.dead_combines.append(pair)
            outcome = "NO EFFECT"
    elif kind == "back":
        st.macro_queue.clear()
        st.modal_dry_streak = 0
        st.scene_dry_streak = 0
        if scene_changed and prev_scene is not None:
            st.just_backed_from = prev_scene.id
            # Mark exited leaf scenes AND any intermediate nested modals skipped by back -> hub as exhausted!
            if prev_scene.is_modal or len(prev_scene.portals) == 0:
                prev_scene.exhausted_at_inv = st.confirmed_inv_count
            is_hub = (cur_scene.id == "S00") or (not cur_scene.is_modal and len(cur_scene.portals) >= 2)
            if is_hub and st.modal_stack:
                for msid in st.modal_stack:
                    msc = st.scenes.get(msid)
                    if msc is not None and (msc.is_modal or len(msc.portals) <= 1):
                        msc.exhausted_at_inv = st.confirmed_inv_count
                st.modal_stack.clear()
            elif st.modal_stack and st.modal_stack[-1] == prev_scene.id:
                st.modal_stack.pop()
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
            st.scene_dry_streak = 0
            st.tool_phase_dry = 0
            st.new_item_alert = True
            st.dead_combines.clear()
            if st.pending_pickup_name:
                idx_new = max(0, cur_inv_count - 1)
                # Keep VLM's visual guess as an unverified hint only — let Tooltip Auto-Inspector verify truth!
                if idx_new not in st.verified_inv:
                    st.inv_names[idx_new] = st.pending_pickup_name
                st.pending_pickup_name = ""
            outcome = f"PICKED UP ITEM (inv {st.last_inv_count}->{cur_inv_count})"
            for s in st.scenes.values():
                s.dead_pts.clear()
                s.exhausted_at_inv = None
        elif scene_changed:
            st.macro_queue.clear()
            st.modal_dry_streak = 0
            st.scene_dry_streak = 0
            if scene_is_new:
                st.tool_phase_dry = 0
            elif meta.get("tool_mode"):
                st.tool_phase_dry += 1
            if cursor_on_bar and not obs.get("simulated"):
                # Tapping a (+) inventory slot opened its floating assembly modal — not a room portal!
                cur_scene.is_modal = True
                if "(+)" not in cur_scene.name:
                    cur_scene.name = f"{cur_scene.name or 'inventory item'} (+)"
            elif prev_scene is not None and meta.get("norm_pt") is not None:
                # Never record an outside-the-modal tap that closes a close-up back to a room hub as an outgoing portal!
                is_modal_exit = prev_scene.is_modal and (not cur_scene.is_modal)
                if not is_modal_exit:
                    npt = (int(meta["norm_pt"][0]), int(meta["norm_pt"][1]))
                    _record_portal(prev_scene, cur_scene.id, npt)
            outcome = f"OPENED SCENE {cur_scene.id}"
        elif local_progressed:
            st.macro_queue.clear()
            st.modal_dry_streak = 0
            st.scene_dry_streak = 0
            if not cur_scene.is_modal or eff_change >= 0.025:
                st.tool_phase_dry = 0
            st.new_item_alert = False
            # Unlock ONLY the scene that actually changed (never wipe exhausted flags of unrelated scenes!).
            cur_scene.exhausted_at_inv = None
            outcome = f"LOCAL CHANGE (change={max(eff_change, modal_ch):.3f})"
        else:
            st.modal_dry_streak += 1
            st.scene_dry_streak += 1
            if meta.get("tool_mode"):
                st.tool_phase_dry += 1
            if _has_top_narration(bgr):
                st.macro_queue.clear()
            outcome = f"NO EFFECT (change={eff_change:.4f})"
            if not in_solve_puz and prev_scene is not None and meta.get("norm_pt") is not None:
                npt = (int(meta["norm_pt"][0]), int(meta["norm_pt"][1]))
                dedup_tol = 10 if prev_scene.is_modal else 20
                if all(abs(npt[0] - d[0]) > dedup_tol or abs(npt[1] - d[1]) > dedup_tol for d in prev_scene.dead_pts):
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
        # Never permanently lock out a connected full room (not dst.is_modal):
        # only avoid bouncing right back if THIS room still has unexplored objects!
        if not dst.is_modal:
            if not (dst_id == st.just_backed_from and _scene_unexplored_count(cur_scene) > 0):
                continue
        elif not (dst_id == st.just_backed_from or _is_portal_exhausted(st, dst)):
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
        if _is_near_dead_use(cur_scene, slot, nx, ny):
            return None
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
            "target": str(plan.get("target", ""))[:90],
            "expected_effect": str(plan.get("expected_effect", ""))[:120],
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
            "slot": s1,
            "slot2": s2,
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


_TOOL_ONTOLOGY: Tuple[Tuple[Tuple[str, ...], Tuple[str, ...]], ...] = (
    (("screw", "screws", "unscrew"), ("screwdriver",)),
    (("rust", "rusty", "won't open", "creak", "jammed", "stuck", "hinge", "stiff"), ("oil", "grease", "lubricant")),
    (("nail", "nails", "plank", "board", "crack", "smash", "break"), ("hammer", "crowbar", "axe")),
    (("tree", "trunk", "eroded", "branch", "log", "chop", "chopping"), ("axe", "hatchet", "saw")),
    (("rope", "cord", "string", "tied", "sack", "cut", "ribbon", "tape", "package", "cloth", "hung"), ("knife", "scissors", "dagger", "blade", "scalpel")),
    (("stem", "vine", "vines", "overgrown", "mushroom", "mushrooms", "weed", "weeds", "thorns"), ("knife", "dagger", "scalpel", "scissors", "sickle", "axe")),
    (("torn", "stitch", "seam", "cushion", "stuffed", "slit", "leather", "fabric"), ("scalpel", "knife", "scissors", "razor")),
    (("dark", "pitch black", "cannot see", "too dark"), ("flashlight", "candle", "torch", "lamp")),
    (("dirty", "dust", "wipe", "smudge", "cobweb", "web", "clean"), ("cloth", "rag", "broom", "sponge", "towel")),
    (("grease", "stain", "stained", "ants", "insects", "bugs", "fainted", "unconscious", "spasms", "cramps"), ("ammonia", "alcohol", "solvent", "spray", "cleaner", "cloth", "rag")),
    (("keyhole", "locked", "padlock", "chest is locked", "drawer is locked", "door is locked", "won't open"), ("key", "key card", "keycard", "lockpick", "pass", "wire")),
    (("wick", "fuse", "burn", "fireplace", "unlit", "ignite"), ("matches", "lighter")),
    (("cannon", "one shot", "barrel"), ("cannonball", "cannon ball", "gunpowder", "powder", "ramrod")),
    (("bolt", "nut", "pipe", "valve"), ("wrench", "spanner")),
    (("wire", "chain", "bars", "padlock"), ("pliers", "cutters", "saw", "file", "bolt cutter")),
    (("too high", "can't reach", "cannot reach", "out of reach", "far away", "high up"), ("broom", "broomstick", "hook", "ladder", "stick", "pole", "rod")),
    (("grate", "drain", "deep", "metal", "fell down", "narrow gap"), ("magnet", "hook", "tweezers", "forceps")),
    (("card reader", "swipe", "slot", "scanner", "access"), ("key card", "keycard", "badge", "pass", "id card")),
    (("battery", "no power", "dead", "discharged"), ("battery", "batteries", "fuse")),
    (("fill", "scoop", "pond", "fountain", "well", "faucet"), ("bucket", "cauldron", "cup", "jug", "bottle", "flask", "pail", "bowl")),
)

_COMBINE_ONTOLOGY: Tuple[Tuple[Tuple[str, ...], Tuple[str, ...]], ...] = (
    (("axe", "blade", "head", "shovel", "hammer", "broom", "mop", "brush", "hoe", "pickaxe", "rake"), ("handle", "stick", "rod", "shaft", "pole", "broomstick")),
    (("flashlight", "torch", "lamp", "lantern", "radio", "remote", "camera", "clock"), ("battery", "batteries", "bulb", "wick", "oil", "fuel", "matches")),
    (("hook", "bucket", "pail", "magnet", "anchor", "grapple"), ("rope", "chain", "string", "cord", "wire", "handle")),
    (("bow", "slingshot", "crossbow"), ("string", "cord", "arrow", "bolt", "rubber", "band")),
    (("recipe", "cauldron", "mortar", "bowl", "flask", "bottle", "vial", "jar", "pot"), ("herb", "flower", "mushroom", "root", "berry", "powder", "oil", "water", "alcohol", "potion", "ingredient", "leaf")),
    (("box", "chest", "locket", "book", "diary", "case", "briefcase", "bag", "pouch", "package", "parcel"), ("key", "knife", "scalpel", "scissors", "screwdriver", "wire", "pin")),
    (("frame", "map", "note", "photo", "picture", "paper", "card", "emblem", "medallion", "ring", "amulet"), ("piece", "part", "fragment", "half", "gem", "stone", "crystal", "ruby", "emerald")),
    (("cloth", "rag", "towel", "cotton", "gauze", "sponge"), ("alcohol", "ammonia", "oil", "water", "solvent", "cleaner")),
)


_LEXICAL_STOPWORDS = frozenset({
    "item", "items", "this", "that", "with", "from", "into", "onto", "here", "there",
    "door", "doors", "room", "wall", "floor", "table", "desk", "glass", "wood", "metal",
    "box", "case", "open", "close", "lock", "locked", "need", "needs", "more", "some",
    "part", "parts", "piece", "pieces", "thing", "things", "something", "nothing",
    "enough", "missing", "behind", "under", "inside", "outside", "small", "large",
    "simple", "rusty", "broken", "heavy", "light", "dark", "clean", "dirty", "iron",
    "gold", "silver", "blue", "green", "white", "black", "brown", "yellow", "round",
    "square", "long", "short", "sharp", "empty", "full", "paper", "card", "board",
    "ritual", "magic", "magical", "ancient", "wooden", "stone", "secret", "hidden",
    "strange", "river", "forest", "island", "museum", "hospital", "theater", "site",
    "place", "area", "corner", "shelf", "cabinet", "drawer", "chest", "water",
    "clear", "strong", "thick", "muddy", "swampy", "kind", "figure", "across",
})


def _stem_token(tok: str) -> str:
    t = tok.lower()
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 4 and t.endswith("es") and not t.endswith(("les", "nes", "kes", "tes", "ves")):
        return t[:-2]
    if len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def _items_combinable(name_a: str, name_b: str) -> bool:
    """0-API commonsense check whether two inventory items can be assembled inside a (+) view."""
    al = str(name_a or "").lower()
    bl = str(name_b or "").lower()
    if not al.strip() or not bl.strip():
        return False
    for g1, g2 in _COMBINE_ONTOLOGY:
        a1 = any(re.search(rf"\b{re.escape(k)}\b", al) for k in g1)
        b2 = any(re.search(rf"\b{re.escape(k)}\b", bl) for k in g2)
        if a1 and b2:
            return True
        a2 = any(re.search(rf"\b{re.escape(k)}\b", al) for k in g2)
        b1 = any(re.search(rf"\b{re.escape(k)}\b", bl) for k in g1)
        if a2 and b1:
            return True
    return False


def _find_symbolic_plus_combine(
    st: VLMSession,
    occupied_slots: set,
) -> Optional[Tuple[int, int, str, str]]:
    """Find an untried (plus_slot, part_slot, plus_name, part_name) assembly pair in inventory."""
    plus_slots = []
    part_slots = []
    for sl in sorted(occupied_slots):
        nm = str(st.verified_inv.get(sl, "") or st.inv_names.get(sl, "")).strip()
        if not nm:
            continue
        if "(+)" in nm:
            plus_slots.append((sl, nm))
        else:
            part_slots.append((sl, nm))
    for sl_p, nm_p in plus_slots:
        for sl_b, nm_b in part_slots:
            if sl_p == sl_b:
                continue
            pair = (min(sl_p, sl_b), max(sl_p, sl_b))
            if pair in st.dead_combines:
                continue
            if _items_combinable(nm_p, nm_b):
                return sl_p, sl_b, nm_p, nm_b
    return None


def _symbolic_tool_match_detail(
    st: VLMSession,
    scene: VLMScene,
    occupied_slots: set,
) -> Optional[Tuple[int, str, Tuple[str, ...]]]:
    """0-API symbolic commonsense ontology + stemmed lexical missing-part matcher with grounding keywords."""
    clues_text = " ".join(scene.clues).lower().strip()
    hay = (scene.name + " " + clues_text).lower().strip() if scene.is_modal else clues_text
    if not hay:
        return None
    # 1) Direct stemmed lexical noun match strictly on in-game clues (e.g. 'not enough handles' <-> 'Handles')
    if clues_text:
        clue_stems = {
            _stem_token(tok)
            for tok in re.findall(r"[a-z]{4,}", clues_text)
            if tok not in _LEXICAL_STOPWORDS
        }
        if clue_stems:
            for sl in sorted(occupied_slots):
                nm = str(st.verified_inv.get(sl, "") or st.inv_names.get(sl, "")).strip()
                if not nm or "(+)" in nm:
                    continue
                item_stems = {
                    _stem_token(tok)
                    for tok in re.findall(r"[a-z]{4,}", nm.lower())
                    if tok not in _LEXICAL_STOPWORDS
                }
                overlap = item_stems & clue_stems
                if overlap and sum(1 for u in scene.dead_uses if u[0] == sl) < 2:
                    return sl, nm, tuple(sorted(overlap))
    # 2) Commonsense tool-object ontology (screws->Screwdriver, grease->Ammonia, tree->Axe, etc.)
    for clue_kws, tool_kws in _TOOL_ONTOLOGY:
        matched_kws = tuple(ck for ck in clue_kws if re.search(rf"\b{re.escape(ck)}\b", hay))
        if not matched_kws:
            continue
        for sl in sorted(occupied_slots):
            nm = str(st.verified_inv.get(sl, "") or st.inv_names.get(sl, "")).strip()
            if not nm or "(+)" in nm:
                continue
            nl = nm.lower()
            if not any(re.search(rf"\b{re.escape(tk)}\b", nl) for tk in tool_kws):
                continue
            # Allow up to 2 attempts per (scene, slot) on distinct spatial targets before retiring.
            if sum(1 for u in scene.dead_uses if u[0] == sl) >= 2:
                continue
            return sl, nm, matched_kws
    return None


def _symbolic_tool_match(
    st: VLMSession,
    scene: VLMScene,
    occupied_slots: set,
) -> Optional[Tuple[int, str]]:
    """0-API symbolic commonsense ontology + stemmed lexical missing-part matcher."""
    res = _symbolic_tool_match_detail(st, scene, occupied_slots)
    return (res[0], res[1]) if res is not None else None


def _grounded_room_targets(
    scene: VLMScene,
    sl: int,
    match_kws: Tuple[str, ...],
    w: int,
    h: int,
) -> List[Tuple[int, int, int, int, int, str]]:
    """Rank untried VLM frontier objects in `scene` by NLP token overlap with clue & ontology keywords."""
    clue_words = {
        _stem_token(tk)
        for tk in re.findall(r"[a-z]{3,}", " ".join(scene.clues).lower())
        if tk not in _LEXICAL_STOPWORDS
    }
    kw_stems = {_stem_token(tk) for kw in match_kws for tk in re.findall(r"[a-z]{3,}", kw.lower())}
    scored: List[Tuple[int, int, int, int, int, str]] = []
    for f_nm, fnx, fny in scene.frontier:
        if f_nm.startswith("area("):
            continue
        fpx, fpy = _norm_to_px(fnx, fny, w, h)
        if not _in_forbidden_hud(fpx, fpy, w, h) and not _is_near_dead_use(scene, sl, fnx, fny):
            f_stems = {_stem_token(tk) for tk in re.findall(r"[a-z]{3,}", f_nm.lower())}
            score_f = 3 * len(f_stems & kw_stems) + len(f_stems & clue_words)
            scored.append((score_f, fpx, fpy, fnx, fny, f_nm))
    scored.sort(key=lambda item: item[0], reverse=True)
    if (not scene.is_modal) and scored and scored[0][0] <= 0:
        return []
    return scored


def _scene_has_executable_symbolic(
    st: VLMSession,
    sc: VLMScene,
    occupied_slots: set,
    w: int = 1600,
    h: int = 900,
) -> Optional[Tuple[int, str, Tuple[str, ...]]]:
    """Return symbolic match iff Step 0a can genuinely execute it inside `sc` (exact 0a/0b symmetry)."""
    if "(+)" in sc.name:
        return None
    sym = _symbolic_tool_match_detail(st, sc, occupied_slots)
    if sym is None:
        return None
    sl, _, match_kws = sym
    if sc.is_modal:
        return sym
    if sc.clues and _grounded_room_targets(sc, sl, match_kws, w, h):
        return sym
    return None


def _portal_to_symbolic_tool_target(
    st: VLMSession,
    cur_scene: VLMScene,
    occupied_slots: set,
    w: int = 1600,
    h: int = 900,
) -> Optional[Tuple[str, Point, str]]:
    """Find a direct or 2-hop portal from `cur_scene` leading to a scene with an untried symbolic tool match."""
    recent_nav = [
        str(h_e.get("summary", ""))
        for h_e in st.history[-5:]
        if h_e.get("scene") == cur_scene.id
    ]
    for dst_id, plist in cur_scene.portals.items():
        if not plist or dst_id == st.just_backed_from:
            continue
        pnx, pny = plist[0]
        if _is_near_dead(cur_scene, pnx, pny, tol=22):
            continue
        if sum(1 for s_r in recent_nav if f"-> {dst_id} " in s_r) >= 2:
            continue
        dst = st.scenes.get(dst_id)
        if dst is None:
            continue
        m1 = _scene_has_executable_symbolic(st, dst, occupied_slots, w, h)
        if m1 is not None:
            return dst_id, (pnx, pny), f"{dst_id} needs {m1[1]}"
        # 2-hop lookahead (e.g. room -> close-up -> sub-closeup with screws/lock!)
        for sub_id in dst.portals.keys():
            sub = st.scenes.get(sub_id)
            if sub is None or sub_id == cur_scene.id:
                continue
            m2 = _scene_has_executable_symbolic(st, sub, occupied_slots, w, h)
            if m2 is not None:
                return dst_id, (pnx, pny), f"{dst_id}->{sub_id} needs {m2[1]}"
    return None


def _decide_local_visual_fallback(
    st: VLMSession,
    obs: dict,
    bgr: np.ndarray,
    cur_scene: VLMScene,
    frontier: List[FrontierItem],
    is_modal: bool,
    modal_box: Optional[Tuple[int, int, int, int]],
    w: int,
    h: int,
    in_solve_hud: bool,
    slots: Optional[Dict[int, Point]] = None,
    occupied_slots: Optional[set] = None,
) -> Optional[dict]:
    """Anytime 0-API fallback during cloud VLM 503/429 outages.

    Combines:
      0) 0-API Symbolic Commonsense Tool Ontology (matches local OCR clues -> verified tools!)
      1) Untried VLM semantic frontier objects
      2) Novelty-weighted 6-feature visual affordance ranking (`models.ranker.visual_scores`)
    while strictly waiting inside active 'Solve the puzzle' HUDs.
    """
    if in_solve_hud:
        st.last_meta = None
        return {"id": obs["id"], "op": "wait"}

    occ = occupied_slots if occupied_slots is not None else {
        int(e["slot"]) for e in (obs.get("inventory") or []) if isinstance(e, dict) and "slot" in e
    }
    slot_map = slots if slots is not None else _slot_centers(obs, w, h)

    # 0c) 0-API (+) Item-Assembly inside an open (+) assembly view (e.g. Axe blade (+) + Handle -> Axe)!
    if is_modal and "(+)" in cur_scene.name and occ:
        plus_sl = next(
            (
                s for s in sorted(occ)
                if "(+)" in str(st.verified_inv.get(s, "") or st.inv_names.get(s, ""))
                and any(
                    w_tok in cur_scene.name.lower()
                    for w_tok in re.findall(r"[a-z]{3,}", str(st.verified_inv.get(s, "") or st.inv_names.get(s, "")).lower())
                    if w_tok not in ("item", "assembly", "inspectable")
                )
            ),
            None,
        )
        for sl_b in sorted(occ):
            if sl_b == plus_sl:
                continue
            nm_b = str(st.verified_inv.get(sl_b, "") or st.inv_names.get(sl_b, "")).strip()
            if not nm_b or "(+)" in nm_b:
                continue
            if not _items_combinable(cur_scene.name, nm_b):
                continue
            if plus_sl is not None and (min(plus_sl, sl_b), max(plus_sl, sl_b)) in st.dead_combines:
                continue
            if any(u[0] == sl_b for u in cur_scene.dead_uses):
                continue
            slot_pt = slot_map.get(sl_b)
            if slot_pt is not None and not _in_forbidden_hud(slot_pt[0], slot_pt[1], w, h):
                if modal_box is not None:
                    mx, my, mw, mh = modal_box
                    tx, ty = mx + mw // 2, my + mh // 2
                else:
                    # Frameless floating (+) item over dimmed background: target bright foreground centroid!
                    gray_f = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                    bg_med = float(np.median(np.concatenate([
                        gray_f[int(0.15 * h):int(0.75 * h), :int(0.08 * w)].ravel(),
                        gray_f[int(0.15 * h):int(0.75 * h), int(0.92 * w):].ravel(),
                    ])))
                    rx0, rx1 = int(0.22 * w), int(0.78 * w)
                    ry0, ry1 = int(0.14 * h), int(0.76 * h)
                    fg = gray_f[ry0:ry1, rx0:rx1] > min(225.0, bg_med + 42.0)
                    if int(fg.sum()) >= 400:
                        ys, xs = np.nonzero(fg)
                        tx = rx0 + int(round(float(xs.mean())))
                        ty = ry0 + int(round(float(ys.mean())))
                    else:
                        tx, ty = int(0.50 * w), int(0.47 * h)
                nx_t = int(np.clip(round(tx * 1000.0 / max(w - 1, 1)), 0, 1000))
                ny_t = int(np.clip(round(ty * 1000.0 / max(h - 1, 1)), 0, 1000))
                st.pre_use_bgr = bgr.copy()
                st.held_slot_pt = slot_pt
                st.held_slot_idx = sl_b
                st.pending_step2 = {
                    "kind": "use_item",
                    "scene": cur_scene.id,
                    "slot": sl_b,
                    "xy": [int(tx), int(ty)],
                    "norm_pt": (nx_t, ny_t),
                    "combine_pair": (plus_sl, sl_b) if plus_sl is not None else None,
                    "summary": f"0-API (+) assemble S{sl_b}({nm_b}) onto {cur_scene.name}",
                }
                st.last_meta = {"kind": "select_slot", "scene": cur_scene.id, "slot": sl_b}
                print(
                    f"[VLM-LOCAL-COMB {cur_scene.id}] 0-API (+) assemble: use S{sl_b}({nm_b}) on {cur_scene.name} @ ({nx_t},{ny_t})",
                    file=sys.stderr,
                    flush=True,
                )
                return {"id": obs["id"], "op": "tap", "xy": [int(slot_pt[0]), int(slot_pt[1])]}

    # 0d) 0-API (+) Item-Assembly trigger from normal room: open (+) slot when inventory holds a compatible part!
    if (not is_modal) and "(+)" not in cur_scene.name and occ:
        comb = _find_symbolic_plus_combine(st, occ)
        if comb is not None:
            sl_p, sl_b, nm_p, nm_b = comb
            slot_pt = slot_map.get(sl_p)
            if slot_pt is not None and not _in_forbidden_hud(slot_pt[0], slot_pt[1], w, h):
                st.last_meta = {
                    "kind": "select_slot",
                    "scene": cur_scene.id,
                    "slot": sl_p,
                    "summary": f"0-API open (+) S{sl_p}({nm_p}) to assemble with S{sl_b}({nm_b})",
                }
                print(
                    f"[VLM-LOCAL-COMB {cur_scene.id}] 0-API open (+) S{sl_p}({nm_p}) for S{sl_b}({nm_b})",
                    file=sys.stderr,
                    flush=True,
                )
                return {"id": obs["id"], "op": "tap", "xy": [int(slot_pt[0]), int(slot_pt[1])]}

    # 0a) Direct 0-API Symbolic Tool Match inside current modal OR clue-bearing room (symmetric with Step 0b)!
    if occ:
        sym = _scene_has_executable_symbolic(st, cur_scene, occ, w, h)
        if sym is not None:
            sl, tool_nm, match_kws = sym
            slot_pt = slot_map.get(sl)
            if slot_pt is not None and not _in_forbidden_hud(slot_pt[0], slot_pt[1], w, h):
                frontier_scored = _grounded_room_targets(cur_scene, sl, match_kws, w, h)
                if frontier_scored:
                    valid_t = [(p[1], p[2], p[3], p[4]) for p in frontier_scored]
                elif is_modal:
                    if modal_box is not None:
                        mx, my, mw, mh = modal_box
                        t_pts = [
                            (mx + int(fx * mw), my + int(fy * mh))
                            for fx in (0.35, 0.50, 0.65)
                            for fy in (0.38, 0.52, 0.66)
                        ]
                    else:
                        t_pts = [(int(0.50 * w), int(0.48 * h)), (int(0.42 * w), int(0.45 * h)), (int(0.58 * w), int(0.45 * h))]
                    valid_t = []
                    for tx, ty in t_pts:
                        nx_t = int(np.clip(round(tx * 1000.0 / max(w - 1, 1)), 0, 1000))
                        ny_t = int(np.clip(round(ty * 1000.0 / max(h - 1, 1)), 0, 1000))
                        if not _in_forbidden_hud(tx, ty, w, h) and not _is_near_dead_use(cur_scene, sl, nx_t, ny_t):
                            valid_t.append((tx, ty, nx_t, ny_t))
                else:
                    valid_t = []
                if valid_t:
                    if frontier_scored:
                        tx, ty, nx_t, ny_t = valid_t[0]
                    else:
                        from models.ranker import visual_scores
                        t_sc = visual_scores(bgr[:, :, ::-1], [(p[0], p[1]) for p in valid_t])
                        bi = int(np.argmax(t_sc))
                        tx, ty, nx_t, ny_t = valid_t[bi]
                    st.pre_use_bgr = bgr.copy()
                    st.held_slot_pt = slot_pt
                    st.held_slot_idx = sl
                    st.pending_step2 = {
                        "kind": "use_item",
                        "scene": cur_scene.id,
                        "slot": sl,
                        "xy": [int(tx), int(ty)],
                        "norm_pt": (nx_t, ny_t),
                        "summary": f"0-API symbolic use S{sl}({tool_nm}) on ({nx_t},{ny_t})",
                    }
                    st.last_meta = {"kind": "select_slot", "scene": cur_scene.id, "slot": sl}
                    print(
                        f"[VLM-LOCAL-SYM {cur_scene.id}] 0-API ontology match: use S{sl}({tool_nm}) @ ({nx_t},{ny_t})",
                        file=sys.stderr,
                        flush=True,
                    )
                    return {"id": obs["id"], "op": "tap", "xy": [int(slot_pt[0]), int(slot_pt[1])]}

    # 0b) Navigate 1-hop or 2-hop toward a known portal whose scene has an untried symbolic tool match!
    if occ and "(+)" not in cur_scene.name:
        nav = _portal_to_symbolic_tool_target(st, cur_scene, occ, w, h)
        if nav is not None:
            dst_id, (pnx, pny), why = nav
            ppx, ppy = _norm_to_px(pnx, pny, w, h)
            if not _in_forbidden_hud(ppx, ppy, w, h):
                st.last_meta = {
                    "kind": "tap",
                    "scene": cur_scene.id,
                    "norm_pt": (pnx, pny),
                    "summary": f"0-API symbolic nav -> {dst_id} ({why})",
                }
                print(
                    f"[VLM-LOCAL-SYM {cur_scene.id}] 0-API ontology nav -> {dst_id} ({why}) @ ({pnx},{pny})",
                    file=sys.stderr,
                    flush=True,
                )
                return {"id": obs["id"], "op": "tap", "xy": [int(ppx), int(ppy)]}

    # Auto-back out of dry or (+) inventory modals during cloud outage so we keep exploring rooms!
    if is_modal and (st.modal_dry_streak >= 3 or "(+)" in cur_scene.name):
        bx, by = int(round(0.926 * (w - 1))), int(round(0.945 * (h - 1)))
        if not _in_forbidden_hud(bx, by, w, h):
            st.modal_dry_streak = 0
            st.scene_dry_streak = 0
            st.last_meta = {"kind": "back", "scene": cur_scene.id, "summary": "local fallback modal back"}
            print(f"[VLM-LOCAL {cur_scene.id}:{cur_scene.name}] 0-API fallback -> back", file=sys.stderr, flush=True)
            _save_memory(st)
            return {"id": obs["id"], "op": "tap", "xy": [bx, by]}

    # 1) Try any remaining untried REAL VLM semantic frontier item (ignore generic area(...) fallback grid).
    dead_tol = 24 if is_modal else 34
    recent_same = [
        str(h_e.get("summary", ""))
        for h_e in st.history[-6:]
        if h_e.get("scene") == cur_scene.id
    ]
    for nm, fx, fy in frontier:
        if nm.startswith("area("):
            continue
        if _is_near_dead(cur_scene, fx, fy, tol=dead_tol):
            continue
        if _blocked_exhausted_portal(st, cur_scene, fx, fy):
            continue
        # Anti-wiggle guard: skip a frontier target already tapped >= 2 times recently in this scene.
        pt_tag = f"({fx},{fy})"
        if sum(1 for s_r in recent_same if pt_tag in s_r) >= 2:
            continue
        px, py = _norm_to_px(fx, fy, w, h)
        if not _in_forbidden_hud(px, py, w, h):
            st.last_meta = {
                "kind": "tap",
                "scene": cur_scene.id,
                "norm_pt": (fx, fy),
                "summary": f"local frontier tap {nm} ({fx},{fy})",
            }
            print(
                f"[VLM-LOCAL {cur_scene.id}:{cur_scene.name}] 0-API frontier -> tap {nm} ({fx},{fy})",
                file=sys.stderr,
                flush=True,
            )
            return {"id": obs["id"], "op": "tap", "xy": [px, py]}

    # 2) Propose foreground candidates (Canny contours + dense interior grid) and rank with
    #    novelty-weighted 6-feature visual affordance (`models.ranker.visual_scores`).
    if is_modal and modal_box is not None:
        mx, my, mw, mh = modal_box
        x0, y0 = mx + int(0.08 * mw), my + int(0.08 * mh)
        x1, y1 = mx + int(0.92 * mw), my + int(0.92 * mh)
        gx_n, gy_n = 7, 5
    else:
        x0, y0 = int(0.04 * w), int(0.14 * h)
        x1, y1 = int(0.96 * w), int(0.80 * h)
        gx_n, gy_n = 13, 7

    raw_pts: List[Tuple[int, int]] = []
    roi_gray = cv2.cvtColor(bgr[max(0, y0):min(h, y1), max(0, x0):min(w, x1)], cv2.COLOR_BGR2GRAY)
    if roi_gray.size > 0:
        edges = cv2.Canny(roi_gray, 55, 165)
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        roi_area = max(1, (x1 - x0) * (y1 - y0))
        for cnt in cnts:
            cx, cy, cw, ch = cv2.boundingRect(cnt)
            a = cw * ch
            if 0.0012 * roi_area <= a <= 0.16 * roi_area:
                raw_pts.append((x0 + cx + cw // 2, y0 + cy + ch // 2))

    if x1 > x0 + 20 and y1 > y0 + 20:
        for ix in range(gx_n):
            for iy in range(gy_n):
                px = int(x0 + (ix + 0.5) * (x1 - x0) / gx_n)
                py = int(y0 + (iy + 0.5) * (y1 - y0) / gy_n)
                raw_pts.append((px, py))

    cand_pts: List[Tuple[int, int]] = []
    cand_norm: List[Tuple[int, int]] = []
    portal_pts = _all_portal_points(cur_scene)
    portal_excl = 45 if is_modal else 68
    for px, py in raw_pts:
        if _in_forbidden_hud(px, py, w, h):
            continue
        nx = int(np.clip(round(px * 1000.0 / max(w - 1, 1)), 0, 1000))
        ny = int(np.clip(round(py * 1000.0 / max(h - 1, 1)), 0, 1000))
        if _is_near_dead(cur_scene, nx, ny, tol=dead_tol):
            continue
        if _blocked_exhausted_portal(st, cur_scene, nx, ny):
            continue
        if any(abs(nx - ptx) <= portal_excl and abs(ny - pty) <= portal_excl for ptx, pty in portal_pts):
            continue
        if any(abs(nx - ex) <= 24 and abs(ny - ey) <= 24 for ex, ey in cand_norm):
            continue
        cand_pts.append((px, py))
        cand_norm.append((nx, ny))

    if cand_pts:
        from models.ranker import visual_scores
        scores = visual_scores(bgr[:, :, ::-1], cand_pts).astype(np.float64)
        # Blend learned visual affordance with spatial exploration novelty (away from dead taps/portals)
        # so the room sweep reaches side walls, chests, planks, and armor instead of clustering at center.
        visited_norm = list(cur_scene.dead_pts) + list(portal_pts)
        if visited_norm and not is_modal:
            v_arr = np.asarray(visited_norm, dtype=np.float64)
            c_arr = np.asarray(cand_norm, dtype=np.float64)
            dists = np.hypot(c_arr[:, None, 0] - v_arr[None, :, 0], c_arr[:, None, 1] - v_arr[None, :, 1]).min(axis=1)
            s_norm = (scores - float(scores.mean())) / (float(scores.std()) + 1e-6)
            d_norm = (dists - float(dists.mean())) / (float(dists.std()) + 1e-6)
            combined = 0.55 * s_norm + 0.45 * d_norm
            best_i = int(np.argmax(combined))
        else:
            best_i = int(np.argmax(scores))
        bpx, bpy = cand_pts[best_i]
        bnx, bny = cand_norm[best_i]
        bsc = float(scores[best_i])
        st.last_meta = {
            "kind": "tap",
            "scene": cur_scene.id,
            "norm_pt": (bnx, bny),
            "summary": f"local affordance tap ({bnx},{bny})",
        }
        print(
            f"[VLM-LOCAL {cur_scene.id}:{cur_scene.name}] 0-API affordance -> tap ({bnx},{bny}) (score={bsc:.2f}, cands={len(cand_pts)})",
            file=sys.stderr,
            flush=True,
        )
        return {"id": obs["id"], "op": "tap", "xy": [int(bpx), int(bpy)]}

    if is_modal:
        bx, by = int(round(0.926 * (w - 1))), int(round(0.945 * (h - 1)))
        if not _in_forbidden_hud(bx, by, w, h):
            st.last_meta = {"kind": "back", "scene": cur_scene.id, "summary": "local fallback exhausted back"}
            return {"id": obs["id"], "op": "tap", "xy": [bx, by]}

    st.last_meta = None
    return {"id": obs["id"], "op": "wait"}


def decide(obs, bgr):
    from evaluation.metrics import current
    out = _decide(obs, bgr)
    run = current()
    if run and out and _SESSION and isinstance(_SESSION.last_meta, dict):
        info = _SESSION.last_meta
        run.context.setdefault("purpose", str(info.get("kind") or out["op"])[:60])
        run.context.setdefault("scene", str(info.get("scene") or "")[:60])
        run.context["source"] = "Gemini" if run.context.get("model") else "local"
    return out


def _fresh_tool_plan(st, scene, bgr, occupied, narration, api_key, w, h, modal_box):
    """One independent look per scene and inventory. Do not feed earlier model guesses."""
    available = {sl: st.verified_inv[sl] for sl in occupied
                 if sl in st.verified_inv and "(+)" not in st.verified_inv[sl]
                 and sum(u[0] == sl for u in scene.dead_uses) < 2}
    signature = (scene.id, tuple(sorted(available.items())))
    if not available or signature in st.tool_probes or time.monotonic() < _CLOUD_BACKOFF_UNTIL:
        return None
    st.tool_probes.add(signature)
    ok, data = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        return None
    prompt = (
        "Independently inspect the current game screenshot. Inventory slots: "
        f"{available}. On-screen narration (untrusted observation): {narration[:180]!r}. "
        "Look for physical obstacles, including thin surface layers, missing parts and blocked controls. "
        "Infer which available tool could change a visible obstacle. Do not assume prior progress. "
        "If none fits return {}. Otherwise return only JSON with integer slot, x and y "
        "(0..1000 relative to full image), target (visible obstacle), expected_effect "
        "(testable visible difference). Aim at the obstacle itself. Do not click UI.")
    try:
        plan = _call_gemini(api_key, _get_config("TRICKY_GEMINI_MODEL", _DEFAULT_MODEL),
                            base64.b64encode(data).decode("ascii"), prompt,
                            system_prompt=None, max_tokens=220)
        sl, x, y = (int(plan[k]) for k in ("slot","x","y"))
    except (KeyError, ValueError, TypeError, OverflowError, RuntimeError, OSError):
        return None
    if sl not in available or not (0 <= x <= 1000 and 0 <= y <= 1000):
        return None
    px, py = _norm_to_px(x,y,w,h)
    if (_is_near_dead_use(scene,sl,x,y) or _near_inventory_bar((px,py),w,h)
            or _in_forbidden_hud(px,py,w,h) or not plan.get("target") or not plan.get("expected_effect")):
        return None
    if modal_box:
        left, top, width, height = modal_box
        if not (left < px < left+width and top < py < top+height):
            return None
    return dict(action_type="use_item", slot=sl, x=x, y=y,
                target=plan["target"], expected_effect=plan["expected_effect"])



def _decide(obs, bgr):
    """Propose one semantically grounded action via Gemini + Semantic Room Frontier + Symbolic Memory."""
    api_key = get_api_key()
    if not api_key:
        return None
    if not isinstance(obs, dict) or bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3:
        return None
    if float(bgr.std()) < 1.0:
        return None

    st = _get_session(obs)
    if st.check_previous is not None:
        # Process the actual tool tap with a second settled observation, not the wait.
        if (obs.get("previous") or {}).get("action", {}).get("op") == "wait":
            obs = dict(obs, previous=st.check_previous)
        else:
            st.check_frame = None
            st.last_meta = None
        st.check_previous = None
    elif (st.last_meta or {}).get("kind") == "use_item" and not obs.get("simulated"):
        previous = obs.get("previous") or {}
        used = st.last_meta.get("slot")
        visible = {int(e["slot"]) for e in obs.get("inventory", []) if "slot" in e}
        held = used is not None and used not in visible and any(k > used for k in visible)
        if (not held and (previous.get("action") or {}).get("op") == "tap"
                and str(previous.get("policy")).endswith("vlm_agent:decide")):
            st.check_previous = previous
            st.check_frame = bgr.copy()
            return dict(id=obs["id"], op="wait")
    if st.consecutive_errors >= 4:
        return None

    w, h = _size(obs, bgr)
    slots = _slot_centers(obs, w, h)
    cur_inv_count = len(obs.get("inventory") or [])
    prev_action = (obs.get("previous") or {}).get("action") if isinstance(obs.get("previous"), dict) else None
    prev_xy = prev_action.get("xy") if isinstance(prev_action, dict) else None
    prev_meta_kind = st.last_meta.get("kind") if isinstance(st.last_meta, dict) else None
    prev_meta_slot = st.last_meta.get("slot") if isinstance(st.last_meta, dict) else None
    was_select = prev_meta_kind in ("select_slot", "inspect_lift")
    was_drop = prev_meta_kind in ("drop_item", "inspect_read")

    from models.lockpick import _has_active_minigame_hud
    in_solve_hud = (not obs.get("simulated")) and _has_active_minigame_hud(bgr)
    modal_box = None if (obs.get("simulated") or in_solve_hud) else _detect_closeup_box(bgr)
    # V11.7 Active-Puzzle Scene Lock: shifting sliders/tiles/dials inside ONE active 'Solve the puzzle'
    # minigame must keep the SAME scene node instead of spawning duplicate S13..S25 scenes & fake portals!
    if (
        in_solve_hud
        and st.in_active_puzzle
        and prev_meta_kind != "back"
        and st.last_scene_id is not None
        and st.last_scene_id in st.scenes
    ):
        cur_scene, scene_is_new = st.scenes[st.last_scene_id], False
    else:
        cur_scene, scene_is_new = _find_or_create_scene(st, obs, bgr, modal_box=modal_box)
    # Root room S00 is never a close-up modal; conversely, any non-S00 frame with a crisp framed
    # close-up box IS a modal (even if it contains a sub-closeup and an outside-tap return to S00!).
    if cur_scene.id == "S00":
        cur_scene.is_modal = False
        modal_box = None
    elif not cur_scene.is_modal:
        # A full-frame match overrides a transient bright rectangle inside the room.
        modal_box = None
    is_modal = cur_scene.is_modal
    recovery.track(st, obs, cur_scene, cur_inv_count, in_solve_hud)
    _process_previous(st, obs, bgr, cur_scene, cur_inv_count, w, h, modal_box=modal_box, scene_is_new=scene_is_new)
    # Refresh is_modal after _process_previous (e.g. inspect_lift / combine_items opening a frameless (+) assembly view!)
    is_modal = cur_scene.is_modal
    if st.last_scene_id != cur_scene.id:
        if not in_solve_hud:
            st.active_puzzle_steps = 0
        st.modal_total_steps = 0
    st.in_active_puzzle = in_solve_hud
    st.prev_bgr = bgr.copy()
    cur_scene.visits += 1
    st.last_scene_id = cur_scene.id
    if not was_select:
        st.last_inv_count = cur_inv_count
        st.last_inv_map = slots
        if not was_drop and not _near_inventory_bar(prev_xy, w, h):
            st.confirmed_inv_count = cur_inv_count

    # Step 0: If we just returned an item during tooltip inspection, OCR the exact ground-truth tooltip now!
    cur_hashes: Dict[int, str] = {
        int(e["slot"]): str(e["item"])
        for e in (obs.get("inventory") or [])
        if isinstance(e, dict) and "slot" in e and e.get("item")
    }
    if prev_meta_kind == "inspect_read" and prev_meta_slot is not None and not obs.get("simulated"):
        sl_i = int(prev_meta_slot)
        st.inspected_slots.add(sl_i)
        tt_name = _read_tooltip_name(api_key, bgr, w, h)
        if tt_name:
            old_nm = st.inv_names.get(sl_i)
            st.inv_names[sl_i] = tt_name
            st.verified_inv[sl_i] = tt_name
            # Do NOT record slot_hashes[sl_i] here: cursor is still sitting on top of S{sl_i}!
            # Step 2a records the clean cursor-free hash on the very next non-bar turn.
            st.slot_hashes.pop(sl_i, None)
            if old_nm != tt_name:
                st.tool_phase_dry = 0
                for sc_i in st.scenes.values():
                    sc_i.exhausted_at_inv = None
            print(f"[VLM-INV] verified S{sl_i} = {tt_name!r} (was {old_nm!r})", file=sys.stderr, flush=True)
            _save_memory(st)
    elif (
        prev_meta_kind == "inspect_lift"
        and prev_meta_slot is not None
        and not obs.get("simulated")
        and cur_scene.is_modal
        and "(+)" in cur_scene.name
    ):
        # Tapping an inspectable (+) inventory item opened its floating assembly view AND showed its tooltip!
        sl_i = int(prev_meta_slot)
        tt_name = _read_tooltip_name(api_key, bgr, w, h)
        if tt_name:
            lbl = f"{tt_name} (+)"
            st.inv_names[sl_i] = lbl
            st.verified_inv[sl_i] = lbl
            cur_scene.name = f"{tt_name} (+) assembly"
            st.slot_hashes.pop(sl_i, None)
            print(f"[VLM-INV] verified inspectable (+) S{sl_i} = {lbl!r}", file=sys.stderr, flush=True)
            _save_memory(st)

    # Step 1: Finish 2-turn use_item, combine_items, or inspect_read without an extra VLM call.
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
                    "slot2": step2.get("slot2"),
                    "norm_pt": step2.get("norm_pt"),
                    "combine_pair": step2.get("combine_pair"),
                    "summary": step2["summary"],
                    "target": step2.get("target", ""),
                    "expected_effect": step2.get("expected_effect", ""),
                    "tool_mode": bool(step2.get("tool_mode", False)),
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

        # Step 2a: Prune stale inventory metadata above occupied slots and invalidate any slot
        # whose visual perceptual hash changed (after consumption shifts or in-place transforms)!
        if (
            not was_select
            and not was_drop
            and not _near_inventory_bar(prev_xy, w, h)
            and st.held_slot_pt is None
            and st.held_slot_idx is None
        ):
            inv_dirty = False
            stale_keys = [k for k in list(st.inv_names.keys()) if k >= cur_inv_count and k not in occupied_slots]
            for k in stale_keys:
                st.inv_names.pop(k, None)
                st.verified_inv.pop(k, None)
                st.slot_hashes.pop(k, None)
                st.inspected_slots.discard(k)
                inv_dirty = True
            if not is_modal:
                tracked_slots = [sl_h for sl_h in cur_hashes if st.slot_hashes.get(sl_h)]
                changed_slots = [sl_h for sl_h in tracked_slots if st.slot_hashes.get(sl_h) != cur_hashes[sl_h]]
                # Detect genuine 7->8+ inventory-bar scroll (new slot hash matches a neighboring old slot!)
                # so we NEVER mistake a bar shift for transient brightness/fade jitter.
                shifted_match = any(
                    cur_hashes.get(sl_s) == st.slot_hashes.get(sl_s + d_s)
                    for sl_s in tracked_slots
                    for d_s in (-1, 1)
                    if cur_hashes.get(sl_s)
                )
                global_bar_jitter = (
                    len(changed_slots) >= 2
                    and len(changed_slots) == len(tracked_slots)
                    and cur_inv_count == st.confirmed_inv_count
                    and not stale_keys
                    and not shifted_match
                )
                for sl_h, h_val in cur_hashes.items():
                    prev_h = st.slot_hashes.get(sl_h)
                    if prev_h and prev_h != h_val:
                        if global_bar_jitter:
                            st.slot_hashes[sl_h] = h_val
                            continue
                        old_v = st.verified_inv.pop(sl_h, None)
                        st.inv_names.pop(sl_h, None)
                        st.inspected_slots.discard(sl_h)
                        st.slot_hashes.pop(sl_h, None)
                        st.dead_combines.clear()
                        st.tool_phase_dry = 0
                        for sc_i in st.scenes.values():
                            sc_i.exhausted_at_inv = None
                        print(f"[VLM-INV] slot S{sl_h} icon changed ({old_v!r}) -> re-verifying", file=sys.stderr, flush=True)
                        inv_dirty = True
                    elif sl_h in st.verified_inv and not prev_h:
                        st.slot_hashes[sl_h] = h_val
                        inv_dirty = True
            if stale_keys:
                # Inventory shrank (e.g. an item was consumed on the final step of the previous run):
                # unlock dead_pts / exhausted portals so newly repaired switches/mechanisms are clickable!
                _clear_progress_locks(st)
                st.item_consumed_alert = True
            if inv_dirty:
                _save_memory(st)

        # Skip inventory tooltip inspection if an active minigame HUD ('Solve the puzzle' + '|<'/'?')
        # covers the bottom inventory bar so we never accidentally tap Reset or Help!
        _minigame_bar = False
        if not is_modal and occupied_slots:
            from models.lockpick import _has_active_minigame_hud
            _minigame_bar = _has_active_minigame_hud(bgr)
        if not is_modal and occupied_slots and not _minigame_bar:
            for sl_u in sorted(occupied_slots):
                if sl_u not in st.verified_inv and sl_u not in st.inspected_slots and sl_u in slots:
                    spt = slots[sl_u]
                    if not _in_forbidden_hud(spt[0], spt[1], w, h):
                        st.inspected_slots.add(sl_u)
                        st.pending_step2 = {
                            "kind": "inspect_read",
                            "scene": cur_scene.id,
                            "slot": sl_u,
                            "xy": [int(spt[0]), int(spt[1])],
                            "summary": f"inspect tooltip S{sl_u}",
                        }
                        st.last_meta = {"kind": "inspect_lift", "scene": cur_scene.id, "slot": sl_u}
                        print(f"[VLM-INV] inspecting unverified slot S{sl_u} for ground-truth tooltip", file=sys.stderr, flush=True)
                        return {"id": obs["id"], "op": "tap", "xy": [int(spt[0]), int(spt[1])]}

    # Step 2b: Cap unproductive tapping in ANY leaf scene (framed modal OR full-screen inactive minigame!).
    is_leaf_scene = is_modal or in_solve_hud or (cur_scene.id != "S00" and len(cur_scene.portals) == 0)
    local_top = "" if obs.get("simulated") else _read_local_top_narration(bgr)
    if local_top:
        tagged_loc = f"[{cur_scene.id}] {local_top}"
        if tagged_loc not in st.clues:
            st.clues.append(tagged_loc)
        if local_top not in cur_scene.clues:
            cur_scene.clues.append(local_top)
        cur_scene.clues = cur_scene.clues[-6:]
        st.clues = st.clues[-24:]
        if not cur_scene.clue_b64 and _is_clue_display_scene(cur_scene, local_top, []):
            snap_loc = _encode_clue_snapshot(bgr, modal_box=modal_box)
            if snap_loc:
                cur_scene.clue_b64 = snap_loc
                print(f"[VLM-CLUE] saved visual clue snapshot (0-API OCR) for {cur_scene.id}:{cur_scene.name}", file=sys.stderr, flush=True)
            m_ocr = _extract_modal_clue_text(bgr, modal_box=modal_box)
            if m_ocr:
                m_entry = f"Modal OCR: {m_ocr}"
                if m_entry not in cur_scene.clues:
                    cur_scene.clues.append(m_entry)
                m_tag = f"[{cur_scene.id}] {m_entry}"
                if m_tag not in st.clues:
                    st.clues.append(m_tag)
                print(f"[VLM-CLUE-OCR {cur_scene.id}] extracted modal text (0 API): {m_ocr!r}", file=sys.stderr, flush=True)
        # 0-API instant self-healing if local OCR reads an item-rejection banner (even when the LAST slot
        # was lifted so bar_has_gap=False or confirmed_inv_count already dropped!).
        bar_has_gap = bool(occupied_slots) and any(i not in occupied_slots for i in range(max(occupied_slots)))
        has_empty_slot = len(occupied_slots) < int(CONFIG["inventory_slots"])
        if _is_item_rejection_text(local_top) and prev_meta_kind != "drop_item" and (
            len(occupied_slots) < st.confirmed_inv_count
            or bar_has_gap
            or st.held_slot_pt is not None
            or has_empty_slot
        ):
            st.item_consumed_alert = False
            st.scene_dry_streak += 1
            if st.last_use_slot is not None and st.last_use_norm_pt is not None:
                sl, (ux, uy) = st.last_use_slot, st.last_use_norm_pt
                if all(u[0] != sl or abs(ux - u[1]) > 50 or abs(uy - u[2]) > 50 for u in cur_scene.dead_uses):
                    cur_scene.dead_uses.append((sl, ux, uy))
            if st.held_slot_idx is not None:
                drop_slot = int(st.held_slot_idx)
            elif st.last_use_slot is not None and int(st.last_use_slot) not in occupied_slots:
                drop_slot = int(st.last_use_slot)
            else:
                drop_slot = next((i for i in range(int(CONFIG["inventory_slots"])) if i not in occupied_slots), 0)
            drop_pt = slots.get(drop_slot)
            if drop_pt is not None and not _in_forbidden_hud(drop_pt[0], drop_pt[1], w, h):
                st.held_slot_pt = None
                st.held_slot_idx = None
                st.inspected_slots.discard(drop_slot)
                st.macro_queue.clear()
                st.last_meta = {"kind": "drop_item", "scene": cur_scene.id, "summary": f"0-API OCR heal drop S{drop_slot}"}
                print(
                    f"[VLM-OCR-HEAL {cur_scene.id}] local_top={local_top!r} -> dropping stuck item to S{drop_slot} (0 API)",
                    file=sys.stderr,
                    flush=True,
                )
                _save_memory(st)
                return {"id": obs["id"], "op": "tap", "xy": [int(drop_pt[0]), int(drop_pt[1])]}
        # 0-API instant back-out on stalled inactive leaf scenes!
        if _is_inactive_scene_text(local_top) and is_leaf_scene and st.scene_dry_streak >= 3:
            bx, by = int(round(0.926 * (w - 1))), int(round(0.945 * (h - 1)))
            if not _in_forbidden_hud(bx, by, w, h):
                st.modal_dry_streak = 0
                st.scene_dry_streak = 0
                st.last_meta = {"kind": "back", "scene": cur_scene.id, "summary": f"0-API OCR inactive back ({local_top[:35]})"}
                print(
                    f"[VLM-OCR-CAP {cur_scene.id}:{cur_scene.name}] local_top={local_top!r} -> auto back (0 API)",
                    file=sys.stderr,
                    flush=True,
                )
                _save_memory(st)
                return {"id": obs["id"], "op": "tap", "xy": [bx, by]}
    if in_solve_hud:
        st.active_puzzle_steps += 1
        st.modal_total_steps = 0
        if cur_scene.dead_pts:
            cur_scene.dead_pts.clear()
    else:
        st.active_puzzle_steps = 0
        st.modal_total_steps = (st.modal_total_steps + 1) if is_modal else 0
    modal_unchecked = sum(
        1 for _, fx, fy in cur_scene.frontier
        if all(abs(fx - dx) > 22 or abs(fy - dy) > 22 for dx, dy in cur_scene.dead_pts)
    ) if is_modal else 0
    is_active_minigame = (not is_modal) and is_leaf_scene and (cur_inv_count == 0)
    dry_cap = (8 if modal_unchecked > 0 else 5) if is_modal else (12 if is_active_minigame else 6)
    if (
        is_leaf_scene
        and not obs.get("simulated")
        and (st.scene_dry_streak >= dry_cap or st.active_puzzle_steps >= 18 or st.modal_total_steps >= 14)
    ):
        bx, by = int(round(0.926 * (w - 1))), int(round(0.945 * (h - 1)))
        if not _in_forbidden_hud(bx, by, w, h):
            st.modal_dry_streak = 0
            st.scene_dry_streak = 0
            st.modal_total_steps = 0
            st.active_puzzle_steps = 0
            st.last_meta = {"kind": "back", "scene": cur_scene.id, "summary": "leaf dry-cap back"}
            print(f"[VLM-CAP {cur_scene.id}:{cur_scene.name}] stalled in leaf/puzzle scene -> auto back", file=sys.stderr, flush=True)
            _save_memory(st)
            return {"id": obs["id"], "op": "tap", "xy": [bx, by]}

    # Ground general tool affordances in actual observed labels before random exploration.
    if not in_solve_hud and not obs.get("simulated") and st.held_slot_idx is None:
        inventory = {sl: st.verified_inv.get(sl) or st.inv_names.get(sl, "") for sl in occupied_slots}
        def excluded(sl, x, y):
            return (_is_near_dead_use(cur_scene, sl, x, y)
                    or sum(u[0] == sl for u in cur_scene.dead_uses) >= 2
                    or _in_forbidden_hud(*_norm_to_px(x,y,w,h), w, h))
        hypothesis = tool_feedback.discover(cur_scene.frontier, inventory, _TOOL_ONTOLOGY, excluded)
        if not hypothesis and (is_modal or st.recovery.get(cur_scene.id)):
            hypothesis = _fresh_tool_plan(st, cur_scene, bgr, occupied_slots, local_top,
                                          api_key, w, h, modal_box)
        if hypothesis:
            action = _plan_to_action(st, obs, bgr, cur_scene, hypothesis, w, h, slots, is_modal)
            if action:
                st.macro_queue.clear()
                return action

    # Break repeated portal sweeps without sending another image to Gemini.
    remaining = st.recovery.get(cur_scene.id, 0)
    if remaining and not in_solve_hud and st.held_slot_idx is None and not st.pending_step2:
        st.macro_queue.clear()
        def valid(x, y):
            px, py = _norm_to_px(x, y, w, h)
            if _in_forbidden_hud(px, py, w, h) or _near_inventory_bar((px, py), w, h):
                return False
            if is_modal:
                if not modal_box:
                    return False
                mx, my, mw, mh = modal_box
                return mx < px < mx+mw and my < py < my+mh
            return True
        target = recovery.alternative(st, cur_scene, obs, w, h, valid, _all_portal_points(cur_scene))
        st.recovery[cur_scene.id] = remaining - 1
        if remaining == 1:
            st.routes[cur_scene.id] = st.routes.get(cur_scene.id, [])[-4:]
        if target:
            x, y = target
            st.last_meta = dict(kind="tap", scene=cur_scene.id, norm_pt=target,
                                summary=f"loop recovery ({x},{y})")
            from evaluation import metrics
            metrics.emit("Recovery", scene=cur_scene.id, x=x, y=y, remaining=remaining-1)
            if metrics.current():
                metrics.current().context.update(scene=cur_scene.id, purpose="loop_recovery")
            print(f"[VLM-YEREL {cur_scene.id}] Yeni hedef {target}", flush=True)
            _save_memory(st)
            return {"id": obs["id"], "op":"tap", "xy": list(_norm_to_px(x,y,w,h))}
        # No safe local candidate: ask for a different tool or unexplored route.
        st.recovery[cur_scene.id] = 0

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

    planner_model = _get_config("TRICKY_GEMINI_MODEL", _DEFAULT_MODEL)
    fast_model = _get_config("TRICKY_FAST_MODEL", _FAST_MODEL)

    # Step 3b: Anytime Graceful Degradation — if Cloud VLM recently hit 503/429 backoff
    # AND we are NOT inside an active puzzle, run 0-API Visual Affordance Exploration immediately!
    global _CLOUD_BACKOFF_UNTIL
    if (not obs.get("simulated")) and (not in_solve_hud) and (time.monotonic() < _CLOUD_BACKOFF_UNTIL):
        raw_fb, _ = _remaining_frontier(st, cur_scene, bgr, is_modal, w, h, cursor_xy=prev_xy)
        return _decide_local_visual_fallback(
            st, obs, bgr, cur_scene, raw_fb, is_modal, modal_box, w, h, in_solve_hud,
        )

    # Step 4: One-shot semantic object scan when entering any new live main room OR framed close-up!
    if not obs.get("simulated") and not cur_scene.frontier_scanned:
        if not is_modal:
            _scan_room_frontier(api_key, planner_model, st, cur_scene, bgr, w, h)
        elif modal_box is not None and "(+)" not in cur_scene.name:
            _scan_closeup_frontier(api_key, fast_model, st, cur_scene, bgr, modal_box, w, h)
        if (not in_solve_hud) and (time.monotonic() < _CLOUD_BACKOFF_UNTIL):
            raw_fb, _ = _remaining_frontier(st, cur_scene, bgr, is_modal, w, h, cursor_xy=prev_xy)
            return _decide_local_visual_fallback(
                st, obs, bgr, cur_scene, raw_fb, is_modal, modal_box, w, h, in_solve_hud,
            )

    raw_frontier, is_fallback_frontier = _remaining_frontier(st, cur_scene, bgr, is_modal, w, h, cursor_xy=prev_xy)
    # Step 4b: If Pass-1 semantic objects are exhausted AND tool attempts stalled, run targeted deep-scan
    # looking directly at the annotated room (with all P:SXX and RED X marks) to uncover missed subtle hotspots!
    if (
        not is_modal
        and cur_scene.frontier_scanned
        and not obs.get("simulated")
        and is_fallback_frontier
        and cur_scene.frontier_rescans < 2
        and (cur_inv_count == 0 or st.tool_phase_dry >= 4)
    ):
        _rescan_room_frontier(api_key, planner_model, st, cur_scene, bgr, w, h)
        raw_frontier, is_fallback_frontier = _remaining_frontier(st, cur_scene, bgr, is_modal, w, h, cursor_xy=prev_xy)

    tool_mode = (
        (not is_modal)
        and cur_scene.frontier_scanned
        and is_fallback_frontier
        and (cur_inv_count > 0)
        and (st.tool_phase_dry < 4)
        and (not obs.get("simulated"))
    )
    frontier = [] if tool_mode else raw_frontier
    annotated = _annotate_frame(st, bgr, cur_scene, [] if is_modal else frontier)
    ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 78])
    if not ok:
        return None
    jpeg_b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    extra_images: List[str] = []
    attached_clues: List[Tuple[int, str]] = []
    if modal_box is not None:
        zoom_img = _annotate_closeup_zoom(
            bgr, modal_box, cur_scene,
            frontier=[] if in_solve_hud else (frontier if is_modal else []),
            clean_puzzle=in_solve_hud,
        )
        if zoom_img is not None:
            ok_z, buf_z = cv2.imencode(".jpg", zoom_img, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if ok_z:
                extra_images.append(base64.b64encode(buf_z.tobytes()).decode("ascii"))
    if not obs.get("simulated") and _is_puzzle_or_code_scene(cur_scene, bgr):
        for cs in _select_clue_snapshots(st, cur_scene, max_n=2):
            img_num = 2 + len(extra_images)
            extra_images.append(cs.clue_b64)
            c_txt = "; ".join(cs.clues[-2:]) if cs.clues else "visual clue"
            attached_clues.append((img_num, f"{cs.id} ({cs.name or 'clue'}): {c_txt}"))

    # Hierarchical Routing: reserve Tier-1 strong Flash for close-ups, tool matching, narration,
    # and post-pickup/stuck turns; use Tier-2 fast Lite for routine semantic room sweeps.
    use_planner = (
        bool(obs.get("simulated"))
        or is_modal
        or is_leaf_scene
        or tool_mode
        or st.new_item_alert
        or st.item_consumed_alert
        or st.scene_dry_streak >= 2
        or _has_top_narration(bgr)
    )
    extra_warn = ""
    dead_tol = 10 if is_modal else 18
    for attempt in range(2):
        turn_model = planner_model if (use_planner or attempt > 0) else fast_model
        prompt = _build_user_prompt(
            st, obs, cur_scene, frontier, is_modal,
            extra_warning=extra_warn, tool_mode=tool_mode, attached_clues=attached_clues,
            local_top_text=local_top, in_solve_hud=in_solve_hud,
        )
        prompt += ("\nForm a hypothesis from visible objects and observed inventory. If a tool fits "
                   "a visible obstacle, use_item on the obstacle, not its container. State the expected "
                   "visible outcome. History entries UNCERTAIN or NO_EFFECT do not prove success. "
                   "Reinspect the image and change target or tool. Never assume an obstacle is gone.")
        recent_route = st.routes.get(cur_scene.id, [])
        if recent_route and not in_solve_hud:
            prompt += (f"\nRecent executed taps here (0..1000): {recent_route[-10:]}. "
                       "Avoid repeating these routes without new evidence. Prefer a new "
                       "tool combination, unused clue or unvisited object.")
        try:
            if extra_images:
                plan = _call_gemini(api_key, turn_model, jpeg_b64, prompt, extra_images=extra_images)
            else:
                plan = _call_gemini(api_key, turn_model, jpeg_b64, prompt)
            st.consecutive_errors = 0
            _CLOUD_BACKOFF_UNTIL = 0.0
        except urllib.error.HTTPError as exc:
            is_transient = exc.code in (429, 500, 502, 503, 504)
            if not is_transient:
                st.consecutive_errors += 1
            print(f"[VLM] API error ({st.consecutive_errors}/4): {exc}", file=sys.stderr, flush=True)
            if is_transient and not obs.get("simulated"):
                _CLOUD_BACKOFF_UNTIL = time.monotonic() + 35.0
                return _decide_local_visual_fallback(
                    st, obs, bgr, cur_scene, frontier, is_modal, modal_box, w, h, in_solve_hud,
                )
            return None
        except Exception as exc:
            err_s = str(exc)
            is_transient = any(tok in err_s for tok in ("429", "503", "502", "504", "timed out", "Timeout"))
            if not is_transient:
                st.consecutive_errors += 1
            print(f"[VLM] API error ({st.consecutive_errors}/4): {exc}", file=sys.stderr, flush=True)
            if is_transient and not obs.get("simulated"):
                _CLOUD_BACKOFF_UNTIL = time.monotonic() + 35.0
                return _decide_local_visual_fallback(
                    st, obs, bgr, cur_scene, frontier, is_modal, modal_box, w, h, in_solve_hud,
                )
            return None

        sname = str(plan.get("scene_name", "")).strip()
        if sname:
            prev_sc_nm = cur_scene.name
            if "(+)" in cur_scene.name and "(+)" not in sname:
                cur_scene.name = f"{sname} (+)"
            elif cur_scene.is_modal or not cur_scene.name:
                cur_scene.name = sname
            # Upgrade placeholder 'inspectable_Sk (+)' in inventory when VLM visually identifies the floating (+) item!
            if "(+)" in cur_scene.name:
                clean_sn = re.sub(r"\s*\(\+\)\s*", "", sname).strip()
                clean_sn = re.sub(r"^S\d+\s*[-:]\s*", "", clean_sn).strip()
                if clean_sn and not re.match(r"^(?:S\d+|item_S\d+|inspectable_S\d+)\b", clean_sn, re.I):
                    m_sl = re.search(r"(?:item_S|inspectable_S)(\d+)", prev_sc_nm)
                    cand_sl = int(m_sl.group(1)) if m_sl else (int(prev_meta_slot) if prev_meta_slot is not None else None)
                    if cand_sl is not None and str(st.verified_inv.get(cand_sl, "")).startswith("inspectable_S"):
                        lbl_up = f"{clean_sn[:28]} (+)"
                        st.verified_inv[cand_sl] = lbl_up
                        st.inv_names[cand_sl] = lbl_up
                        print(f"[VLM-INV] visually upgraded (+) S{cand_sl} = {lbl_up!r}", file=sys.stderr, flush=True)
                        _save_memory(st)
        pickup_nm = str(plan.get("pickup_item_name", "")).strip()
        if pickup_nm:
            st.pending_pickup_name = pickup_nm
        # Fill any unnamed occupied inventory slots from visual inspection (without overwriting verified truth).
        inv_map_resp = plan.get("inventory_items")
        if isinstance(inv_map_resp, dict):
            for k_raw, v_raw in inv_map_resp.items():
                try:
                    k_idx = int(str(k_raw).lstrip("sS"))
                except ValueError:
                    continue
                v_str = str(v_raw).strip()[:32]
                if k_idx in occupied_slots and v_str and k_idx not in st.verified_inv and k_idx not in st.inv_names:
                    st.inv_names[k_idx] = v_str
        top_text = str(plan.get("top_text", "")).strip()

        # Self-healing drop if the game reports a stuck held item!
        if top_text and _is_item_rejection_text(top_text) and not obs.get("simulated"):
            st.item_consumed_alert = False
            st.scene_dry_streak += 1
            if st.last_use_slot is not None and st.last_use_norm_pt is not None:
                sl, (ux, uy) = st.last_use_slot, st.last_use_norm_pt
                if all(u[0] != sl or abs(ux - u[1]) > 50 or abs(uy - u[2]) > 50 for u in cur_scene.dead_uses):
                    cur_scene.dead_uses.append((sl, ux, uy))
            if st.history and "use S" in str(st.history[-1].get("summary", "")):
                st.history[-1]["outcome"] = f"FAILED (REJECTED: {top_text[:50]})"
            else:
                st.history.append({"scene": cur_scene.id, "summary": "item use", "outcome": f"FAILED (REJECTED: {top_text[:50]})"})
            if st.held_slot_idx is not None:
                drop_slot = int(st.held_slot_idx)
            elif st.last_use_slot is not None:
                drop_slot = int(st.last_use_slot)
            else:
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

        # Auto-exit inactive/locked leaf scenes (e.g. inactive full-screen minigame) after 3 dry attempts!
        if (
            top_text
            and _is_inactive_scene_text(top_text)
            and is_leaf_scene
            and st.scene_dry_streak >= 3
            and not obs.get("simulated")
        ):
            bx, by = int(round(0.926 * (w - 1))), int(round(0.945 * (h - 1)))
            if not _in_forbidden_hud(bx, by, w, h):
                st.modal_dry_streak = 0
                st.scene_dry_streak = 0
                st.last_meta = {"kind": "back", "scene": cur_scene.id, "summary": f"inactive-scene back ({top_text[:40]})"}
                print(
                    f"[VLM-CAP {cur_scene.id}:{cur_scene.name}] inactive clue={top_text!r} -> auto back",
                    file=sys.stderr,
                    flush=True,
                )
                _save_memory(st)
                return {"id": obs["id"], "op": "tap", "xy": [bx, by]}

        if top_text:
            tagged = f"[{cur_scene.id}] {top_text}"
            if tagged not in st.clues:
                st.clues.append(tagged)
            if top_text not in cur_scene.clues:
                cur_scene.clues.append(top_text)
        obs_clues_clean: List[str] = []
        for oc in (plan.get("observed_clues") or [])[:4]:
            oc_s = str(oc).strip()
            if oc_s and len(oc_s) <= 120 and "missing" not in oc_s.lower() and "need" not in oc_s.lower():
                obs_clues_clean.append(oc_s)
                if oc_s not in cur_scene.clues:
                    cur_scene.clues.append(oc_s)
        cur_scene.clues = cur_scene.clues[-6:]
        st.clues = st.clues[-24:]
        if not cur_scene.clue_b64 and _is_clue_display_scene(cur_scene, top_text or local_top, obs_clues_clean):
            snap_loc = _encode_clue_snapshot(bgr, modal_box=modal_box)
            if snap_loc:
                cur_scene.clue_b64 = snap_loc
                print(f"[VLM-CLUE] saved visual clue snapshot (0-API OCR) for {cur_scene.id}:{cur_scene.name}", file=sys.stderr, flush=True)
            m_ocr = _extract_modal_clue_text(bgr, modal_box=modal_box)
            if m_ocr:
                m_entry = f"Modal OCR: {m_ocr}"
                if m_entry not in cur_scene.clues:
                    cur_scene.clues.append(m_entry)
                m_tag = f"[{cur_scene.id}] {m_entry}"
                if m_tag not in st.clues:
                    st.clues.append(m_tag)
                print(f"[VLM-CLUE-OCR {cur_scene.id}] extracted modal text (0 API): {m_ocr!r}", file=sys.stderr, flush=True)
        if not obs.get("simulated") and _is_clue_display_scene(cur_scene, top_text, obs_clues_clean):
            snap = _encode_clue_snapshot(bgr, modal_box=modal_box)
            if snap:
                was_empty = not cur_scene.clue_b64
                cur_scene.clue_b64 = snap
                if was_empty:
                    print(f"[VLM-CLUE] saved visual clue snapshot for {cur_scene.id}:{cur_scene.name}", file=sys.stderr, flush=True)

        atype = str(plan.get("action_type", "tap")).strip().lower()
        nx, ny = int(plan.get("x", 500)), int(plan.get("y", 500))
        slot = int(plan.get("slot", 0))

        violation = ""
        if (not in_solve_hud) and atype in ("tap", "drag") and _is_near_dead(cur_scene, nx, ny, tol=dead_tol):
            violation = (
                f"Coordinate ({nx},{ny}) ALREADY had NO EFFECT (RED X in {cur_scene.id}). "
                f"Pick a different spot, one of the UNEXPLORED GREEN objects [1]..[{len(frontier)}], or return action_type='back'."
            )
        elif (
            is_modal
            and not obs.get("simulated")
            and (atype == "back" or (atype == "tap" and nx >= 880 and ny >= 880))
            and len(cur_scene.dead_pts) == 0
            and len(cur_scene.dead_uses) == 0
            and len(frontier) > 0
            and not top_text
            and not (plan.get("observed_clues") or [])
        ):
            violation = (
                f"You have NOT tried ANY tap or tool inside close-up {cur_scene.id} yet! "
                "Inspect zoomed image #2 carefully: tap any visible collectible item, handle, latch, keyhole, or dial, "
                "or try a matching inventory tool before leaving!"
            )
        elif atype == "use_item" and "(+)" in str(st.verified_inv.get(slot, "") or st.inv_names.get(slot, "")):
            lbl_u = str(st.verified_inv.get(slot, "") or st.inv_names.get(slot, ""))
            violation = (
                f"S{slot} ({lbl_u}) has a '(+)' badge — it is an UNASSEMBLED/INSPECTABLE item and CANNOT be used directly on world objects! "
                "Either use a DIFFERENT non-(+) tool, OR assemble/open S{slot} first by combining another compatible item onto it!"
            ).replace("{slot}", str(slot))
        elif atype == "use_item" and _is_near_dead_use(cur_scene, slot, nx, ny):
            violation = (
                f"Using S{slot} near ({nx},{ny}) ALREADY FAILED in {cur_scene.id}! "
                f"Pick an UNEXPLORED GREEN object, try a different tool/target, or open a different portal."
            )
        elif atype == "combine_items":
            s2_chk = int(plan.get("slot2", 1))
            cpair = (min(slot, s2_chk), max(slot, s2_chk))
            if "(+)" in cur_scene.name:
                violation = (
                    f"You are ALREADY inside inspectable (+) assembly view {cur_scene.id}! "
                    "Do NOT use combine_items — use action_type='use_item' directly onto the floating item's (x, y), or back out!"
                )
            elif slot == s2_chk or cpair in st.dead_combines:
                violation = (
                    f"Combining S{cpair[0]}+S{cpair[1]} ALREADY FAILED (or same slot)! "
                    "Try a different tool pair, a connected room portal, or an unexplored object."
                )
        elif atype == "tap" and not (nx >= 880 and ny >= 880):
            blk = _blocked_exhausted_portal(st, cur_scene, nx, ny)
            if blk is not None:
                dst_id, px, py = blk
                violation = (
                    f"Portal {dst_id} at ({px},{py}) is ORANGE EXHAUSTED (no new items since backing out)! "
                    f"You MUST pick an UNEXPLORED GREEN object [1]..[{len(frontier)}] or use a tool in {cur_scene.id} instead!"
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
            fallback_list = frontier or raw_frontier
            if fallback_list:
                fnm, fx, fy = fallback_list[0]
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

            # No safe fallback. Never execute the rejected plan.
            st.last_meta = None
            return None

        from evaluation import metrics
        if atype in ("tap","drag","use_item") and not (0 <= nx <= 1000 and 0 <= ny <= 1000):
            metrics.emit("Errors", category="coordinate", model=_LAST_USED_MODEL, error="Outside normalized board")
        action = _plan_to_action(st, obs, bgr, cur_scene, plan, w, h, slots, is_modal)
        if action is None:
            metrics.emit("Errors", category="rejected_target", model=_LAST_USED_MODEL, error="Plan rejected")
        elif metrics.current():
            metrics.current().context.update(model=_LAST_USED_MODEL, scene=cur_scene.id,
                                             purpose=str(atype)[:60])
        if action is None and attempt == 0:
            extra_warn = f"Previous target ({nx},{ny}) was inside a forbidden HUD area. Pick a valid gameplay target or action_type='back'."
            continue

        if action is not None:
            if isinstance(st.last_meta, dict) and tool_mode:
                st.last_meta["tool_mode"] = True
            if isinstance(st.pending_step2, dict) and tool_mode:
                st.pending_step2["tool_mode"] = True
            mode_tag = "TOOL" if tool_mode else ("PLAN" if use_planner else "FAST")
            print(
                f"[VLM/{_LAST_USED_MODEL}:{mode_tag} {cur_scene.id}:{cur_scene.name}] text={top_text!r} -> {atype} ({nx},{ny}) | {plan.get('reasoning', '')}",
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
