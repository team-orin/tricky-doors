"""Optional repeated capture for GPUs that expose unfinished render buffers."""
import cv2
import numpy as np
import time
from perception.screen import change_ratio

def hud_score(frame):
    b = cv2.resize(frame, (320,180), interpolation=cv2.INTER_AREA).astype(float)
    menu = b[163:176,25:38]
    back = b[163:176,290:303]
    hl = float((menu[:,:,0]-menu[:,:,2]>60).mean())
    hr = float((back[:,:,0]-back[:,:,2]>60).mean())
    return max(hl, hr)

def quality(frame):
    b = cv2.resize(frame, (320,180), interpolation=cv2.INTER_AREA).astype(float)
    # HUD is painted near the end. Prefer the completed overlay and saturated tiles.
    menu = b[163:176,25:38]
    hud = (menu[:,:,0]-menu[:,:,2]>60).mean()
    edges = (b[20:140,:35].mean()+b[20:140,-35:].mean())/2
    saturation = np.ptp(b[12:150,25:-25], axis=2).mean()
    return 180*float(hud) + saturation - .45*edges

def sample(read, n):
    best, score = None, -float('inf')
    for _ in range(n):
        frame = read()
        q = quality(frame)
        if q > score:
            best,score = frame,q
    # On multi-sample GPU burst captures, avoid returning an unfinished no-HUD OpenGL frame
    # by spacing up to 5 brief retries across VSync boundaries until the HUD pass completes.
    if n > 1 and best is not None and hud_score(best) < 0.08:
        for _ in range(5):
            time.sleep(0.025)
            frame = read()
            q = quality(frame)
            if q > score:
                best, score = frame, q
            if hud_score(best) >= 0.08:
                break
    return best

def stable(read,n):
    t0 = time.monotonic()
    end = t0 + 5
    previous = sample(read,n)
    best_pair = None
    best_diff = 1.0
    while time.monotonic()<end:
        time.sleep(.12)
        current = sample(read,n)
        d = change_ratio(previous,current)
        if d<=.02 and (n <= 1 or hud_score(current) >= 0.08 or (time.monotonic() - t0) >= 0.9):
            return current
        if d < best_diff and (n <= 1 or hud_score(current) >= 0.08 or best_pair is None):
            best_diff = d
            best_pair = current
        previous = current
    # Allow ambient water/fire/magic animations (<= 12% shimmer) instead of aborting the run.
    if best_pair is not None and best_diff <= .12:
        return best_pair
    raise RuntimeError("No two consistent captures")

