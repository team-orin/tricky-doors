"""Episode-independent tool hypotheses and conservative visual evidence."""
import base64
import re
import cv2
import numpy as np


def discover(frontier, inventory, relations, excluded):
    """Ground a possible use in an observed object, never in a remembered position."""
    for label, x, y in frontier:
        for cues, tools in relations:
            if not any(re.search(r"\b" + re.escape(cue) + r"s?\b", label.lower()) for cue in cues):
                continue
            for slot, name in inventory.items():
                if "(+)" in name or excluded(slot, x, y):
                    continue
                if any(re.search(r"\b" + re.escape(t) + r"s?\b", name.lower()) for t in tools):
                    return dict(action_type="use_item", slot=slot, x=x, y=y,
                                target=label, expected_effect="visible change to " + label,
                                reasoning=f"Test {name} on {label}")


def compare(before, first, after, xy, verify):
    """Require persistent local evidence and independent visual confirmation."""
    if before is None or first is None or not xy or before.shape != after.shape or first.shape != after.shape:
        return "uncertain", "missing comparison"
    h, w = after.shape[:2]
    x, y = xy
    radius = max(20, round(min(h,w)*.18))
    l, t = max(0,x-radius), max(0,y-radius)
    crops = [f[t:min(h,y+radius), l:min(w,x+radius)] for f in (before, first, after)]
    if not crops[0].size:
        return "uncertain", "outside image"
    def diff(a,b):
        return cv2.absdiff(a,b).mean(axis=2) > 14
    yy, xx = np.ogrid[:crops[0].shape[0], :crops[0].shape[1]]
    mask = ((xx-x+l)**2 + (yy-y+t)**2 > (.16*radius)**2) & (yy+t < h*.86)
    changed = diff(crops[0],crops[2]) & mask
    stable = changed & diff(crops[0],crops[1]) & ~diff(crops[1],crops[2])
    if not mask.any() or changed.sum() < .002*mask.sum():
        return "no_effect", "no visible target change"
    if stable.sum() < .003*mask.sum():
        return "uncertain", "transient change"
    images = []
    for crop in (crops[0],crops[2]):
        ok, buf = cv2.imencode(".jpg",crop)
        if not ok:
            return "uncertain", "encoding failed"
        images.append(base64.b64encode(buf).decode("ascii"))
    try:
        response = verify(*images)
        evidence = str(response.get("evidence") or "").strip()[:180]
        if response.get("effect") == "confirmed" and evidence:
            return "confirmed", evidence
        if response.get("effect") == "unchanged" and evidence:
            return "no_effect", evidence
        return "uncertain", evidence
    except (OSError, RuntimeError, ValueError, AttributeError, TypeError, KeyError):
        return "uncertain", "verification unavailable"
