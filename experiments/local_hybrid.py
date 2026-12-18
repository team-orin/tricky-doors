"""Offline experiment policy. Each process starts with fresh exploration memory."""
import os
from collections import deque
import cv2
from bridge.sampling import hud_score
from models import apartment, escape, explorer_policy, lights, puzzles, lockpick

_recent = deque(maxlen=8)
_session = None
_last_route = None
_missing = 0


def decide(obs, bgr):
    global _session, _missing, _last_route
    sid = obs["id"].split("/")[0]
    if sid != _session:
        _session = sid
        _last_route = None
        _missing = 0
        _recent.clear()
        explorer_policy.reset_state()
    if os.getenv("TRICKY_VLM", "0") != "0" or os.getenv("TRICKY_NO_PERSIST") != "1":
        raise ValueError("Set TRICKY_VLM=0 and TRICKY_NO_PERSIST=1 for isolated runs")
    prev = obs.get("previous") or {}
    if _last_route and prev.get("action", {}).get("id") == _last_route[0]:
        obs = dict(obs, previous=dict(prev, policy=_last_route[1]))
    _last_route = None
    if hud_score(bgr) < .08:
        _missing += 1
        return dict(id=obs["id"], op="stop" if _missing >= 5 else "wait")
    _missing = 0
    prev = obs.get("previous") or {}
    last = prev.get("action", {})
    if last.get("op") == "tap" and prev.get("change", 1) < .015:
        _recent.append(tuple(last["xy"]))
    else:
        _recent.clear()
    # Only leave a stalled close-up when the active blue return control is visible.
    b = cv2.resize(bgr, (320,180)).astype(float)
    back = b[164:176,290:303]
    if len(_recent) == 6 and (back[:,:,0]-back[:,:,2] > 60).mean() > .22:
        _recent.clear()
        print("ROUTE", obs["id"], "backtrack", flush=True)
        w,h = obs["size"]
        return dict(id=obs["id"], op="tap", xy=[round(w*.926),round(h*.945)])
    for model in (lights, lockpick, apartment, escape, puzzles, explorer_policy):
        action = model.decide(obs, bgr)
        if action is None:
            continue
        if action["op"] == "tap":
            x, y = action["xy"]
            w, h = obs["size"]
            if (x/w < .18 and y/h > .85):
                return dict(id=obs["id"], op="stop")
            if _recent.count((x,y)) >= 2:
                if model is explorer_policy:
                    return dict(id=obs["id"], op="stop")
                continue
        _last_route = (obs["id"], model.__name__ + ":decide")
        print("ROUTE", obs["id"], model.__name__, flush=True)
        return action
    return dict(id=obs["id"], op="stop")


