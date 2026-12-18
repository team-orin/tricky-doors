"""Development-only visual retrieval from earlier agent runs. No cloud calls."""
import json
import os
from pathlib import Path

import cv2
import numpy as np

from bridge.schema import reserved, validate
from bridge.sampling import hud_score

ROOT = Path(__file__).resolve().parents[1] / "data" / "live"
_bank = None
_session = None
_used = set()


def describe(bgr):
    thumb = cv2.resize(bgr, (64, 36), interpolation=cv2.INTER_AREA)
    return thumb[2:31, 2:62].astype(np.float32), thumb[32:35, 19:45].astype(np.float32)


def build(root, episode, limit=350):
    if episode not in range(1, 10):
        raise ValueError("Only development episodes 1 to 9")
    logs = []
    for file in root.glob("*.jsonl"):
        with file.open(encoding="utf-8-sig") as f:
            try:
                first = json.loads(f.readline()).get("observation", {})
            except ValueError:
                continue
        if first.get("episode") == episode and first.get("frame"):
            logs.append((first["timestamp"], file))
    bank = []
    for _, file in sorted(logs):
        before = None
        with file.open(encoding="utf-8-sig") as stream:
            for line in stream:
                try:
                    now = json.loads(line).get("observation")
                except ValueError:
                    before = None
                    continue
                if not now:
                    continue
                src, before = before, now
                prev = now.get("previous") or {}
                act = prev.get("action", {})
                if not src or act.get("id") != src["id"] or act.get("op") != "tap":
                    continue
                if src["episode"] != episode or src.get("simulated") or "frame" not in src:
                    continue
                x, y = act["xy"]
                w, h = src["size"]
                gain = len(now["inventory"]) > len(src["inventory"])
                if not gain and prev["change"] < .018 and y < h*.88:
                    continue
                if reserved(x, y, [w, h]) or (x < w*.18 and y > h*.85):
                    continue
                path = (root / src["frame"]).resolve()
                if not path.is_relative_to((root / "frames").resolve()) or not path.is_file():
                    continue
                image = cv2.imread(str(path))
                if image is None or hud_score(image) < .08:
                    continue
                bank.append((*describe(image), x/w, y/h, gain, src["id"]))
                if len(bank) >= limit:
                    return bank
    return bank


def select(bank, used, bgr):
    scene, bar = describe(bgr)
    ranked = []
    for old, inv, u, v, gain, key in bank:
        cell = key.rsplit("/", 1)[0], round(u*50), round(v*30), round(float(scene.mean())/3), round(float(bar.mean())/3)
        if cell in used:
            continue
        diff = float(np.abs(old - scene).mean())
        delta = float(np.abs(inv - bar).mean())
        if diff > 9 or delta > 22 or (v > .88 and delta > 5):
            continue
        score = diff + .32*delta - 3*gain + 4*(v > .88)
        ranked.append((score, u, v, key, cell))
    return min(ranked, default=None)


def decide(obs, bgr):
    global _session, _bank
    if obs.get("split") != "probe" or obs.get("episode") not in range(1, 10):
        return None
    sid = (obs["episode"], obs["id"].split("/")[0])
    if sid != _session:
        _bank = build(Path(os.getenv("TRICKY_CASE_DIR", ROOT)), sid[0])
        _used.clear()
        _session = sid
    if hud_score(bgr) < .08:
        return None
    match = select(_bank, _used, bgr)
    if match is None:
        return None
    cost, u, v, key, cell = match
    w, h = obs["size"]
    action = dict(id=obs["id"], op="tap", xy=[round(u*w), round(v*h)])
    validate(action, obs["id"], obs["size"])
    _used.add(cell)
    print("CASE", key, round(cost, 3), action["xy"], flush=True)
    return action

