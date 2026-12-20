"""Repair old room aliases and track repeated, executed exploration attempts."""
import re
from collections import defaultdict

import numpy as np


def repair_rooms(st):
    # Older room thumbnails came from the HUD-masked 32x18 bridge fingerprint.
    # A closeup uses an unmasked crop. Do not merge inventory assemblies or puzzles.
    rooms = []
    aliases = {}
    for sc in list(st.scenes.values()):
        if "(+)" in sc.name or len(sc.fp) != 576:
            continue
        if any(sc.fp[i] for i in (0, 1, 30, 31, 32, 33, 62, 63, *range(516, 540))):
            continue
        if sc.is_modal and not (sc.portals or "room" in sc.name.lower()):
            continue
        a = np.array(sc.fp, dtype=float)
        if a.std() < 8:
            continue
        for root in rooms:
            diff = np.abs(a - root.fp)
            if diff.mean() > 3 or (diff > 25).mean() > .045:
                continue
            aliases[sc.id] = root.id
            root.is_modal = False
            root.visits += sc.visits
            root.frontier_scanned |= sc.frontier_scanned
            root.frontier_rescans = max(root.frontier_rescans, sc.frontier_rescans)
            for attr in ("dead_pts", "dead_uses", "clues"):
                target = getattr(root, attr)
                for item in getattr(sc, attr):
                    if item not in target:
                        target.append(item)
            for label, x, y in sc.frontier:
                if all(max(abs(x-u), abs(y-v)) > 30 for _, u, v in root.frontier):
                    root.frontier.append((label, x, y))
            for dst, points in sc.portals.items():
                root.portals.setdefault(dst, []).extend(points)
            del st.scenes[sc.id]
            break
        else:
            rooms.append(sc)
    if not aliases:
        return
    def rewrite(s):
        return re.sub(r"\bS\d+\b", lambda m: aliases.get(m[0], m[0]), s)
    for sc in st.scenes.values():
        edges = defaultdict(list)
        for dst, points in sc.portals.items():
            dst = aliases.get(dst, dst)
            if dst != sc.id:
                for x, y in points:
                    if all(max(abs(x-u), abs(y-v)) > 25 for u, v in edges[dst]):
                        edges[dst].append((x, y))
        sc.portals = dict(edges)
        sc.clues = [rewrite(c) for c in sc.clues]
    st.clues = [rewrite(c) for c in st.clues]
    for row in st.history:
        for key in ("scene", "outcome", "summary"):
            if isinstance(row.get(key), str):
                row[key] = rewrite(row[key])
    # Import executed taps once from pre-route memory after collapsing room IDs.
    for row in st.history:
        sid = row.get("scene")
        point = re.match(r"(?:macro )?tap \((\d+),(\d+)\)", row.get("summary", ""))
        if point and sid in aliases.values():
            route = st.routes.setdefault(sid, [])
            route.append([int(x) for x in point.groups()])
            if repeated(route):
                st.recovery[sid] = 4
    print(f"[VLM] {len(aliases)} yinelenen oda kaydı birleştirildi.", flush=True)


def repeated(points):
    # Detect jittered repeated taps and repeated multi-portal sweeps.
    def near(a, b):
        return max(abs(a[0]-b[0]), abs(a[1]-b[1])) <= 48
    for length in range(1, min(8, len(points)//2)+1):
        if all(near(a, b) for a, b in zip(points[-2*length:-length], points[-length:])):
            return True
    # A sweep can revisit the same three portals but skip one background object.
    if len(points) >= 7 and sum(any(near(p, q) for q in points[-16:-3])
                                for p in points[-3:]) == 3:
        return True
    recent = points[-10:]
    return len(recent) >= 6 and sum(any(near(p, q) for q in recent[:i])
                                    for i, p in enumerate(recent)) >= len(recent)//2


def track(st, obs, scene, count, puzzle):
    prev = obs.get("previous") or {}
    meta = st.last_meta or {}
    src = st.scenes.get(meta.get("scene"))
    if puzzle or st.in_active_puzzle or not src:
        return
    if not str(prev.get("policy", "")).endswith("vlm_agent:decide"):
        return
    if (prev.get("action") or {}).get("op") != "tap":
        return
    if count != st.last_inv_count and meta.get("kind") not in ("select_slot", "inspect_lift", "drop_item"):
        st.routes.clear()
        st.recovery.clear()
        return
    point = meta.get("norm_pt")
    if meta.get("kind") != "tap" or not point:
        return
    if src is scene and (prev.get("change") or 0) > .12:
        return
    route = st.routes.setdefault(src.id, [])
    route.append(list(point))
    del route[:-20]
    if repeated(route) and not st.recovery.get(src.id):
        st.recovery[src.id] = 4
        st.macro_queue.clear()
        print(f"[VLM-DÖNGÜ {src.id}] Tekrar algılandı. Yerel keşfe geçiliyor.", flush=True)


def alternative(st, scene, obs, w, h, valid, portals):
    recent = st.routes.get(scene.id, [])
    blocked = list(recent) + list(scene.dead_pts) + list(portals)
    def distance(p):
        return min((max(abs(p[0]-x), abs(p[1]-y)) for x, y in blocked), default=1000)
    candidates = [(round(x*1000/(w-1)), round(y*1000/(h-1))) for x,y in obs.get("candidates", [])]
    for group in ([(x,y) for _,x,y in scene.frontier], candidates):
        choices = [p for p in group if distance(p)>55 and valid(*p)]
        if choices:
            return max(choices, key=distance)
    return None

