"""One observation/action loop for Steam and injected test devices."""
import time
import uuid
from copy import deepcopy

import cv2
from perception.screen import (LayoutConfig, InventoryReader, fingerprint,
                               candidate_points, change_ratio)
from .schema import CONFIG, normalized, reserved, validate


class TrickyDoorsEnv:
    def __init__(self, game, guard, episode=None, split="probe", delay=.7, popups=(), burst=1):
        self.burst = burst
        self.game, self.guard = game, guard
        self.episode, self.split = episode, split
        self.delay, self.popups = delay, popups
        self.size = None
        self.active = False

    def read(self):
        self.guard()
        b = self.game.screenshot()
        self.guard()
        if b.ndim != 3 or b.shape[2] != 3 or min(b.shape[:2]) < 50 or b.std() < 1:
            raise RuntimeError("Invalid or blank frame")
        h, w = b.shape[:2]
        if self.size is not None and self.size != (w, h):
            raise RuntimeError("Frame size changed; reset required")
        self.size = (w, h)
        for name, template in self.popups:
            if template.shape[0] > h or template.shape[1] > w:
                raise RuntimeError(f"Popup template too large: {name}")
            if cv2.matchTemplate(b, template, cv2.TM_CCOEFF_NORMED).max() >= .9:
                raise RuntimeError(f"Popup detected: {name}")
        return b

    def stable(self):
        if self.burst > 1:
            from .sampling import stable
            return stable(self.read,self.burst)
        b = self.read()
        if self.delay == 0:
            return b
        deadline = time.monotonic() + 5
        count = 0
        last_ch = 1.0
        while time.monotonic() < deadline:
            time.sleep(.15)
            new = self.read()
            last_ch = float(change_ratio(b, new))
            count = count + 1 if last_ch <= .02 else 0
            if count >= 2:
                return new
            b = new
        if last_ch <= .12:
            return b
        raise RuntimeError("Scene did not settle")

    def observe(self, previous=None):
        b = self.frame
        points = [[int(x), int(y)] for x,y in candidate_points(b, self.layout, step=max(1, round(self.size[1]/9)))
                  if not reserved(x,y,self.size)]
        self.obs = dict(version=2, id=f"{self.session}/{self.index}",
                        episode=self.episode, split=self.split, timestamp=time.time(),
                        size=list(self.size), previous=previous,
                        scene=[hex(int(h)) for h in fingerprint(b,self.layout)],
                        candidates=points, candidates_uv=[normalized(p,self.size) for p in points],
                        inventory=[dict(slot=int(s), xy=list(map(int,p)), uv=normalized(p,self.size),
                                        item=self.inventory.item_id(h))
                                   for s,p,h in self.inventory.read(b)])
        self.active = True
        return deepcopy(self.obs), b.copy()

    def reset(self):
        """Observe the current scene. Never restart the player's episode."""
        self.active = False
        self.session, self.index = uuid.uuid4().hex, 0
        self.size = None
        self.frame = self.stable()
        w, h = self.size

        def scale(box):
            x, y, width, height = box
            return (round(x*w/1600), round(y*h/900),
                    round(width*w/1600), round(height*h/900))

        self.layout = LayoutConfig(
            width=w, height=h, inventory_bar=scale(CONFIG["inventory_bar"]),
            inventory_slots=CONFIG["inventory_slots"],
            hud_mask=[scale(box) for box in LayoutConfig().hud_mask])
        self.inventory = InventoryReader(self.layout)
        return self.observe()

    def step(self, action, policy="external"):
        if not self.active:
            raise RuntimeError("Call reset() first")
        op, args = validate(action, self.obs["id"], self.size)
        self.active = False
        if op == "stop":
            return None
        if op in ("tap", "drag"):
            if change_ratio(self.frame, self.read()) > .20:
                # Re-read briefly on live captures to ignore 1-2 frame GPU/DWM mid-render buffer tears.
                settled = False
                if self.delay > 0:
                    for _ in range(max(3,self.burst)):
                        time.sleep(.1)
                        if change_ratio(self.frame, self.read()) <= .20:
                            settled = True
                            break
                if not settled:
                    if self.delay > 0:
                        # Live animation/cutscene/flash settled after inference started:
                        # skip the stale action safely and return a fresh observation instead of aborting.
                        before = self.frame
                        self.frame = self.stable()
                        previous = dict(policy=policy, action=dict(id=action["id"], op="wait"),
                                        change=float(change_ratio(before, self.frame)))
                        self.index += 1
                        return self.observe(previous)
                    raise RuntimeError("Scene changed during inference")
            self.guard()
            getattr(self.game, op)(*args)
        time.sleep(self.delay)
        after = self.stable()
        previous = dict(policy=policy, action=deepcopy(action),
                        change=float(change_ratio(self.frame, after)))
        self.frame = after
        self.index += 1
        return self.observe(previous)
