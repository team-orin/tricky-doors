"""Recompute and verify a complete chip puzzle from a live training log."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from bridge.schema import validate
from models import apartment
from solvers.chips import GOAL, chip_plan, move


def observations(log):
    pending = None
    with log.open(encoding="utf-8-sig") as stream:
        for line in stream:
            event = json.loads(line)
            if "observation" in event:
                if pending is not None:
                    raise ValueError("Missing decision")
                pending = event["observation"]
            elif "decision" in event:
                if (pending is None or pending.get("episode") != 1
                        or pending.get("split") != "train" or pending.get("simulated")
                        or event.get("policy") != "models.apartment:decide"):
                    raise ValueError("Expected an uninterrupted episode 1 training run")
                image = (log.parent / pending["frame"]).resolve()
                if not image.is_relative_to((log.parent / "frames").resolve()):
                    raise ValueError("Frame outside recording directory")
                frame = cv2.imdecode(np.frombuffer(image.read_bytes(), np.uint8), 1)
                if frame is None or list(frame.shape[1::-1]) != pending["size"]:
                    raise ValueError("Missing frame or incorrect dimensions")
                yield pending, frame, event["decision"]
                pending = None
            elif "error" in event:
                raise ValueError(event["error"])
    if pending is not None:
        raise ValueError("Incomplete recording")


def verify(rows):
    expected = None
    stopped = False
    for index, (obs, frame, recorded) in enumerate(rows):
        small = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
        state = apartment.read_chips(small)
        if stopped or not state or (expected is not None and state != expected):
            raise ValueError(f"Unexpected board at frame {index}: {state}, expected {expected}")
        plan = chip_plan(state)
        action = apartment.decide(obs, frame)
        validate(action, obs["id"], obs["size"])
        if action != recorded:
            raise ValueError(f"Decision mismatch at frame {index}")
        if plan:
            x, y = apartment.SLOTS[plan[0]]
            w, h = obs["size"]
            if action.get("xy") != [round(x*w/640), round(y*h/360)]:
                raise ValueError("Policy did not tap the planned slot")
            expected = move(state, plan[0])
        else:
            if action["op"] != "stop" or index == 0:
                raise ValueError("Expected a nonempty solution ending in stop")
            stopped = True
        yield frame, state, plan, action
    if not stopped:
        raise ValueError("No confirmed goal frame")


def render(frame, state, plan, action):
    view = cv2.resize(frame, (1152, 648), interpolation=cv2.INTER_AREA)
    if plan:
        x, y = action["xy"]
        center = round(x*1152/frame.shape[1]), round(y*648/frame.shape[0])
        cv2.circle(view, center, 45, (0, 230, 255), 5, cv2.LINE_AA)
    view = cv2.copyMakeBorder(view, 0, 90, 0, 0, cv2.BORDER_CONSTANT, value=(34, 27, 19))
    choice = f"Move {state[plan[0]]} from slot {plan[0]+1}" if plan else "Solved - STOP"
    for y, line in [(681, f"Board  {state}      Goal  {GOAL}      {choice}"),
                    (718, f"Reverse BFS   |   {len(plan)} moves left   |   Training replay   |   Esc to exit")]:
        cv2.putText(view, line, (24, y), cv2.FONT_HERSHEY_SIMPLEX, .78,
                    (232, 244, 246), 2, cv2.LINE_AA)
    return view


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--show", type=int, help="Milliseconds per frame, 0 for manual stepping")
    args = parser.parse_args()
    if args.show is not None and args.show < 0:
        parser.error("Delay must be nonnegative")
    try:
        for i, (frame, state, plan, action) in enumerate(verify(observations(args.log))):
            print(i, state, len(plan), action["op"], action.get("xy", ""))
            if args.show is not None:
                cv2.imshow("Team Orin | Chips", render(frame, state, plan, action))
                if cv2.waitKey(args.show) == 27:
                    return
        print(f"Verified {i} optimal moves and final stop.")
    finally:
        if args.show is not None:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
