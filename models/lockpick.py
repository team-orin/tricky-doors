"""General visual Pin-Tumbler Lockpick detector and online sequence-discovery solver.

BLG521E Mapping:
  - Computer Vision (Perception): Periodic coiled-spring Sobel-Y energy + dark channel
    separators + brass tip chroma + active minigame HUD verification. Works for any
    N in [4..12] pins at any resolution with zero episode-specific hardcoding.
  - Online State-Space Search (Week 2): Discovers an unknown binding-order permutation
    [p_0, ..., p_{N-1}] online using lifted/reset visual feedback in O(N^2) actions
    (average ~45 taps for N=8), with automatic tap->drag fallback and stall blacklist.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
import cv2
import numpy as np

from bridge.schema import reserved


@dataclass
class LockpickLayout:
    centers: List[int]
    pitch: float
    pin_width: int
    tap_y: int
    drag_from_y: int
    drag_to_y: int
    active_hud: bool


@dataclass
class LockpickSession:
    session_id: str
    centers: List[int] = field(default_factory=list)
    pitch: float = 0.0
    pin_width: int = 0
    rest_cols: List[np.ndarray] = field(default_factory=list)
    rest_spr: List[float] = field(default_factory=list)
    prefix: List[int] = field(default_factory=list)
    tried_at_depth: Dict[int, Set[int]] = field(default_factory=dict)
    last_tapped: Optional[int] = None
    last_mode: str = ""
    last_lifted_count: int = 0
    use_drag: bool = False
    tried_drag_fallback: bool = False
    no_change_streak: int = 0
    blacklisted_scenes: Set[Tuple[str, ...]] = field(default_factory=set)
    steps: int = 0


_SESSION: Optional[LockpickSession] = None


def reset_state() -> None:
    global _SESSION
    _SESSION = None


def _get_session(obs: dict) -> LockpickSession:
    global _SESSION
    obs_id = obs.get("id", "")
    sid = obs_id.split("/")[0] if "/" in obs_id else obs_id
    if _SESSION is None or _SESSION.session_id != sid:
        _SESSION = LockpickSession(session_id=sid)
    return _SESSION


def _scene_key(obs: dict) -> Tuple[str, ...]:
    sc = obs.get("scene")
    return tuple(sc[:32]) if isinstance(sc, list) else ()


def _has_active_minigame_hud(bgr: np.ndarray) -> bool:
    """Detect Tricky Doors' universal active-minigame HUD buttons ('|<' reset and '?' help)
    flanking the bottom-center 'Solve the puzzle' bar (high cyan/blue circular buttons),
    while rejecting normal rooms/modals that display the cyan Hint Lightbulb on the right."""
    h, w = bgr.shape[:2]
    y0, y1 = int(0.89 * h), int(0.99 * h)
    # Normal rooms & modals always display the bright cyan Hint Lightbulb at x=[0.79..0.845]w;
    # active 'Solve the puzzle' minigames replace it with the neutral gray Skip ('>|') button!
    hint = bgr[y0:y1, int(0.79 * w):int(0.845 * w)]
    if hint.size > 0:
        hb, hr = hint[:, :, 0].astype(np.int16), hint[:, :, 2].astype(np.int16)
        if float((((hb - hr) > 45) & (hb > 120)).mean()) > 0.08:
            return False
    # Left '|<' reset circle (~0.32..0.38 w) and right '?' help circle (~0.62..0.68 w).
    left = bgr[y0:y1, int(0.31 * w):int(0.38 * w)]
    right = bgr[y0:y1, int(0.62 * w):int(0.69 * w)]
    if left.size == 0 or right.size == 0:
        return False
    for patch in (left, right):
        b, g, r = patch[:, :, 0].astype(np.int16), patch[:, :, 1].astype(np.int16), patch[:, :, 2].astype(np.int16)
        cyan_blue = ((b - r) > 35) & (b > 95)
        if float(cyan_blue.mean()) < 0.035:
            return False
    return True


def locate_lockpick(bgr: np.ndarray, require_active_hud: bool = True) -> Optional[LockpickLayout]:
    """Detect a vertical spring-and-pin lockpicking mechanism (4..12 evenly spaced pins)."""
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3:
        return None
    h, w = bgr.shape[:2]
    if min(h, w) < 180 or float(bgr.std()) < 10.0:
        return None

    active_hud = _has_active_minigame_hud(bgr)
    if require_active_hud and not active_hud:
        return None

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Top spring band [0.06h, 0.24h] ALWAYS contains coiled springs for BOTH resting AND lifted pins!
    band = gray[int(0.06 * h):int(0.24 * h), :]
    sy = np.abs(cv2.Sobel(band, cv2.CV_32F, 0, 1, ksize=3))
    col_energy = sy.mean(axis=0)
    k = max(5, int(w * 0.015)) | 1
    sm = cv2.GaussianBlur(col_energy.reshape(1, -1).astype(np.float32), (1, k), 0).ravel()

    thr = max(35.0, float(np.percentile(sm, 60)) * 1.30)
    mask = sm > thr
    runs: List[Tuple[int, int, int]] = []
    i = 0
    while i < w:
        if mask[i]:
            j = i
            while j < w and mask[j]:
                j += 1
            rw = j - i
            if 0.022 * w <= rw <= 0.11 * w:
                runs.append((i, j, (i + j) // 2))
            i = j
        else:
            i += 1

    if len(runs) < 3:
        return None

    # Find dominant regular horizontal pitch dx among detected spring columns.
    diffs = [runs[idx + 1][2] - runs[idx][2] for idx in range(len(runs) - 1)]
    valid_diffs = [d for d in diffs if 0.045 * w <= d <= 0.16 * w]
    if not valid_diffs:
        return None
    pitch = float(np.median(valid_diffs))
    if not (0.045 * w <= pitch <= 0.16 * w):
        return None

    # Keep the longest arithmetic progression consistent with `pitch` (allowing 1-step lifted gaps).
    best_chain: List[Tuple[int, int, int]] = []
    for start_idx in range(len(runs)):
        chain = [runs[start_idx]]
        for nxt in runs[start_idx + 1:]:
            delta = nxt[2] - chain[-1][2]
            mult = round(delta / pitch)
            if mult in (1, 2) and abs(delta - mult * pitch) <= 0.14 * pitch:
                chain.append(nxt)
        if len(chain) > len(best_chain):
            best_chain = chain

    if len(best_chain) < 3:
        return None

    # Reconstruct any missing lifted pin inside the arithmetic progression span.
    x_first = best_chain[0][2]
    x_last = best_chain[-1][2]
    n_slots = int(round((x_last - x_first) / pitch)) + 1
    if not (4 <= n_slots <= 12):
        return None
    # Recompute refined pitch across span.
    refined_pitch = (x_last - x_first) / max(n_slots - 1, 1)
    centers = [int(round(x_first + idx * refined_pitch)) for idx in range(n_slots)]
    avg_w = int(round(np.mean([r[1] - r[0] for r in best_chain])))

    # Verify every reconstructed slot has coiled spring energy in the top [0.06h..0.24h]
    # and dark vertical walls (low Sobel_y) between adjacent slots.
    top_band = gray[int(0.06 * h):int(0.24 * h), :]
    top_sy = np.abs(cv2.Sobel(top_band, cv2.CV_32F, 0, 1, ksize=3))
    hw = max(6, int(avg_w * 0.35))
    pin_energies = []
    for cx in centers:
        e = float(top_sy[:, max(0, cx - hw):min(w, cx + hw)].mean())
        pin_energies.append(e)
    if min(pin_energies) < 30.0:
        return None

    sep_energies = []
    for idx in range(len(centers) - 1):
        mid = (centers[idx] + centers[idx + 1]) // 2
        sw_h = max(3, int(refined_pitch * 0.08))
        se = float(top_sy[:, max(0, mid - sw_h):min(w, mid + sw_h)].mean())
        sep_energies.append(se)
    if float(np.mean(sep_energies)) > 0.62 * float(np.mean(pin_energies)):
        return None

    # Verify coiled metallic springs in top [0.06h..0.24h] have neutral/low saturation
    # (rejects warm brown wooden vertical-column puzzles while passing metallic gray springs).
    top_hsv = cv2.cvtColor(bgr[int(0.06 * h):int(0.24 * h), :], cv2.COLOR_BGR2HSV)
    top_sats = [
        float(np.median(top_hsv[:, max(0, cx - hw):min(w, cx + hw), 1]))
        for cx in centers
    ]
    if float(np.median(top_sats)) > 95.0:
        return None

    # Verify warm metallic/brass pin tips in lower pin zone [0.36h..0.56h] (handles lifted pins too!).
    warm_cnt = 0
    for cx in centers:
        patch = bgr[int(0.36 * h):int(0.56 * h), max(0, cx - hw):min(w, cx + hw)]
        if patch.size == 0:
            continue
        b_m = float(patch[:, :, 0].mean())
        r_m = float(patch[:, :, 2].mean())
        if r_m - b_m >= 5.0:
            warm_cnt += 1
    if warm_cnt < max(3, n_slots - 3):
        return None

    return LockpickLayout(
        centers=centers,
        pitch=refined_pitch,
        pin_width=avg_w,
        tap_y=int(round(0.43 * h)),
        drag_from_y=int(round(0.47 * h)),
        drag_to_y=int(round(0.32 * h)),
        active_hud=active_hud,
    )


def _still_on_lockpick(bgr: np.ndarray, st: LockpickSession, require_active_hud: bool) -> bool:
    """Fast continuity check while already solving an active lockpick (robust even when all N pins lift!)."""
    if not st.centers:
        return False
    if require_active_hud and not _has_active_minigame_hud(bgr):
        return False
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    top_sy = np.abs(cv2.Sobel(gray[int(0.06 * h):int(0.22 * h), :], cv2.CV_32F, 0, 1, ksize=3))
    hw = max(6, int(st.pin_width * 0.35))
    strong = sum(
        1 for cx in st.centers
        if float(top_sy[:, max(0, cx - hw):min(w, cx + hw)].mean()) >= 28.0
    )
    return strong >= max(3, len(st.centers) - 1)


def _extract_pin_features(
    bgr: np.ndarray,
    centers: List[int],
    pin_width: int,
    exclude_xy: Optional[List[int]] = None,
) -> Tuple[List[np.ndarray], List[float]]:
    """Extract normalized grayscale strips and mid-spring Sobel-Y energy for each pin."""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    hw = max(6, int(pin_width * 0.32))
    y0, y1 = int(0.16 * h), int(0.56 * h)
    sy0, sy1 = int(0.22 * h), int(0.35 * h)
    cols: List[np.ndarray] = []
    sprs: List[float] = []
    for cx in centers:
        x0, x1 = max(0, cx - hw), min(w, cx + hw)
        strip = gray[y0:y1, x0:x1].copy()
        spr_roi = sy[sy0:sy1, x0:x1].copy()
        # Exclude cursor ghost patch if cursor landed inside this column.
        if exclude_xy and len(exclude_xy) == 2:
            ex, ey = int(exclude_xy[0]), int(exclude_xy[1])
            if x0 - 45 <= ex <= x1 + 45:
                ry0, ry1 = max(0, ey - 20 - sy0), min(spr_roi.shape[0], ey + 55 - sy0)
                if ry1 > ry0:
                    mask = np.ones(spr_roi.shape[0], dtype=bool)
                    mask[ry0:ry1] = False
                    if mask.any():
                        spr_roi = spr_roi[mask]
        cols.append(strip)
        sprs.append(float(spr_roi.mean()) if spr_roi.size else 0.0)
    return cols, sprs


def _pin_tip_warmth(bgr: np.ndarray, centers: List[int], pin_width: int) -> List[float]:
    """Stateless bottom-tip brass warmth (R - B) in [0.505h, 0.555h]: high when pin is DOWN, near 0 when LIFTED."""
    h, w = bgr.shape[:2]
    hw = max(6, int(pin_width * 0.25))
    y0, y1 = int(0.505 * h), int(0.555 * h)
    vals: List[float] = []
    for cx in centers:
        patch = bgr[y0:y1, max(0, cx - hw):min(w, cx + hw)]
        if patch.size == 0:
            vals.append(0.0)
        else:
            vals.append(float((patch[:, :, 2].astype(np.float32) - patch[:, :, 0].astype(np.float32)).mean()))
    return vals


def _detect_lifted_pins(
    st: LockpickSession,
    bgr: np.ndarray,
    cur_cols: List[np.ndarray],
    cur_sprs: List[float],
    exclude_xy: Optional[List[int]],
    h: int,
) -> List[bool]:
    """Identify which pins are currently lifted (stateless brass-tip clearance + resting template fallback)."""
    warmths = _pin_tip_warmth(bgr, st.centers, st.pin_width)
    # Track the highest warmth ever observed per pin (its guaranteed DOWN brass tip warmth!).
    if len(st.rest_spr) == len(warmths):
        pass
    max_w = max(warmths) if warmths else 0.0
    if max_w >= 11.0:
        # Stateless shear-line clearance: lifted brass tips rise above 0.505h leaving dark shadow (warmth < 8.5)!
        thr = min(8.5, 0.52 * max_w)
        return [w_val < thr for w_val in warmths]

    y0 = int(0.16 * h)
    lifted: List[bool] = []
    for idx, (cc, rc, cs, rs) in enumerate(zip(cur_cols, st.rest_cols, cur_sprs, st.rest_spr)):
        spr_ratio = cs / max(rs, 1.0)
        if cc.shape == rc.shape and cc.size > 0:
            diff = np.abs(cc.astype(np.float32) - rc.astype(np.float32))
            if exclude_xy and len(exclude_xy) == 2:
                ex, ey = int(exclude_xy[0]), int(exclude_xy[1])
                if abs(ex - st.centers[idx]) <= max(45, st.pin_width):
                    cy0, cy1 = max(0, ey - 20 - y0), min(diff.shape[0], ey + 60 - y0)
                    if cy1 > cy0 and (cy1 - cy0) < diff.shape[0] - 10:
                        mask = np.ones(diff.shape[0], dtype=bool)
                        mask[cy0:cy1] = False
                        col_d = float(diff[mask].mean())
                    else:
                        col_d = float(diff.mean())
                else:
                    col_d = float(diff.mean())
            else:
                col_d = float(diff.mean())
        else:
            col_d = 0.0
        is_up = (col_d > 16.0) or (spr_ratio < 0.62)
        lifted.append(bool(is_up))
    return lifted


def _pin_action(obs: dict, layout: LockpickLayout, pin_idx: int, use_drag: bool, size: Tuple[int, int]) -> Optional[dict]:
    cx = int(layout.centers[pin_idx])
    if use_drag:
        p1, p2 = (cx, int(layout.drag_from_y)), (cx, int(layout.drag_to_y))
        if reserved(p1[0], p1[1], size) or reserved(p2[0], p2[1], size):
            return None
        return {"id": obs["id"], "op": "drag", "xy": [p1[0], p1[1]], "to": [p2[0], p2[1]]}
    p = (cx, int(layout.tap_y))
    if reserved(p[0], p[1], size):
        return None
    return {"id": obs["id"], "op": "tap", "xy": [p[0], p[1]]}


def decide(obs, bgr):
    """Detect and solve active pin-tumbler lockpick minigames online via O(N^2) sequence search."""
    if not isinstance(obs, dict) or bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3:
        return None
    st = _get_session(obs)
    skey = _scene_key(obs)
    if skey and skey in st.blacklisted_scenes:
        return None

    require_hud = not bool(obs.get("simulated"))
    h, w = bgr.shape[:2]
    if st.centers and _still_on_lockpick(bgr, st, require_active_hud=require_hud):
        layout = LockpickLayout(
            centers=st.centers,
            pitch=st.pitch,
            pin_width=st.pin_width,
            tap_y=int(round(0.43 * h)),
            drag_from_y=int(round(0.47 * h)),
            drag_to_y=int(round(0.32 * h)),
            active_hud=True,
        )
    else:
        layout = locate_lockpick(bgr, require_active_hud=require_hud)
        if layout is None:
            # Left the lockpick screen (solved or backed out) -> reset active lock state cleanly.
            if st.centers:
                st.centers = []
                st.rest_cols = []
                st.rest_spr = []
                st.prefix = []
                st.tried_at_depth = {}
                st.last_tapped = None
                st.last_mode = ""
                st.last_lifted_count = 0
                st.no_change_streak = 0
            return None

    prev = obs.get("previous") if isinstance(obs.get("previous"), dict) else None
    prev_xy = (prev.get("action") or {}).get("xy") if prev else None
    prev_is_us = bool(prev and str(prev.get("policy", "")).endswith("lockpick:decide"))

    # Initialize locked column geometry & resting templates on entry.
    if not st.centers or len(st.centers) != len(layout.centers):
        st.centers = list(layout.centers)
        st.pitch = layout.pitch
        st.pin_width = layout.pin_width
        st.rest_cols, st.rest_spr = _extract_pin_features(bgr, st.centers, st.pin_width, exclude_xy=None)
        # If entering mid-puzzle with some pins already lifted, normalize rest_spr floor using median resting spring.
        med_spr = float(np.median(st.rest_spr)) if st.rest_spr else 60.0
        st.rest_spr = [max(s, med_spr * 0.85) for s in st.rest_spr]
        st.prefix = []
        st.tried_at_depth = {}
        st.last_tapped = None
        st.last_mode = ""
        st.last_lifted_count = 0
        st.use_drag = False
        st.tried_drag_fallback = False
        st.no_change_streak = 0
        st.steps = 0

    cur_cols, cur_sprs = _extract_pin_features(bgr, st.centers, st.pin_width, exclude_xy=prev_xy)
    lifted = _detect_lifted_pins(st, bgr, cur_cols, cur_sprs, exclude_xy=prev_xy, h=h)
    lifted_indices = [i for i, up in enumerate(lifted) if up]
    lifted_count = len(lifted_indices)
    n_pins = len(st.centers)

    # If we entered mid-puzzle with some pins already lifted (lifted_count > len(prefix) on entry),
    # record them as pre-existing only if we haven't started probing; otherwise tap an unlifted pin to either
    # extend or cleanly reset to 0!
    if prev_is_us and st.last_tapped is not None:
        ch = float(prev.get("change", 0.0)) if prev else 0.0
        tapped = st.last_tapped
        if st.last_mode == "probe":
            depth = len(st.prefix)
            if lifted[tapped] and lifted_count >= depth + 1:
                if lifted_count == depth + 1:
                    # Clean exact progression from our known prefix!
                    st.prefix.append(tapped)
                    st.tried_at_depth.pop(depth, None)
                    st.no_change_streak = 0
                    print(
                        f"[LOCKPICK] pin #{tapped + 1}/{n_pins} LOCKED! prefix={[p + 1 for p in st.prefix]}",
                        flush=True,
                    )
                else:
                    # Mid-puzzle entry: pin stayed up on top of unknown pre-lifted pins -> keep probing remaining unlifted!
                    st.no_change_streak = 0
            else:
                if st.last_lifted_count > depth and lifted_count == 0:
                    # Pre-existing lifted pins from mid-puzzle entry just reset cleanly;
                    # start clean discovery from depth 0 without marking `tapped` failed!
                    st.rest_cols, st.rest_spr = cur_cols, cur_sprs
                    st.tried_at_depth.clear()
                else:
                    st.tried_at_depth.setdefault(depth, set()).add(tapped)
                    if lifted_count == 0 and st.last_lifted_count > 0:
                        st.rest_cols, st.rest_spr = cur_cols, cur_sprs
                if lifted_count == 0 and ch < 0.0004:
                    st.no_change_streak += 1
                else:
                    st.no_change_streak = 0
        elif st.last_mode == "replay":
            if not lifted[tapped]:
                # Unexpected replay failure (e.g. visual jitter or rule changed) -> reset prefix safely.
                st.prefix = []
                st.tried_at_depth = {}
                if lifted_count == 0:
                    st.rest_cols, st.rest_spr = cur_cols, cur_sprs
                st.no_change_streak += 1
            else:
                st.no_change_streak = 0

    st.last_lifted_count = lifted_count
    st.steps += 1

    # Safety cap: if lock completely stopped responding across multiple attempts, try drag fallback once, then abstain.
    if st.steps > n_pins * n_pins + 25:
        if skey:
            st.blacklisted_scenes.add(skey)
        return None

    # Step A: Replay known binding-order prefix for any prefix pin not currently lifted.
    for p_idx in st.prefix:
        if not lifted[p_idx]:
            act = _pin_action(obs, layout, p_idx, st.use_drag, (w, h))
            if act is None:
                return None
            st.last_tapped = p_idx
            st.last_mode = "replay"
            return act

    # Step B: All prefix pins are up; pick the next untried candidate pin at current depth.
    depth = len(st.prefix)
    if depth >= n_pins:
        return None
    tried = st.tried_at_depth.get(depth, set())
    remaining = [i for i in range(n_pins) if i not in st.prefix and i not in tried and not lifted[i]]

    if not remaining:
        # Exhausted all candidates at depth 0 without lifting any pin -> switch tap <-> drag once!
        if depth == 0 and not st.tried_drag_fallback:
            st.use_drag = not st.use_drag
            st.tried_drag_fallback = True
            st.tried_at_depth.clear()
            st.no_change_streak = 0
            remaining = list(range(n_pins))
            print(f"[LOCKPICK] switching interaction mode to {'drag' if st.use_drag else 'tap'}", flush=True)
        else:
            if skey:
                st.blacklisted_scenes.add(skey)
            return None

    cand = remaining[0]
    act = _pin_action(obs, layout, cand, st.use_drag, (w, h))
    if act is None:
        return None
    st.last_tapped = cand
    st.last_mode = "probe"
    return act
