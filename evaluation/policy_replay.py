"""Same-frame action comparison on a training recording. No mouse or cloud."""
import os
from pathlib import Path
from bridge.chip_demo import observations
from models import apartment, explorer_policy
from solvers.chips import chip_plan, move, EDGES
import cv2


def compare(log):
    os.environ.update(TRICKY_VLM="0", TRICKY_NO_PERSIST="1")
    explorer_policy.reset_state()
    for obs, image, recorded in observations(Path(log)):
        if recorded["op"] == "stop":
            break
        state = apartment.read_chips(cv2.resize(image, (640,360), interpolation=cv2.INTER_AREA))
        w,h = obs["size"]
        for name, policy in (("explorer", explorer_policy), ("symbolic", apartment)):
            # One independent proposal per frame, without inherited action history.
            explorer_policy.reset_state()
            action = policy.decide(dict(obs, previous=None, simulated=True), image) or {}
            x,y = action.get("xy", [-999,-999])
            hit = next((i for i,(a,b) in enumerate(apartment.SLOTS)
                        if (x*640/w-a)**2 + (y*360/h-b)**2 <= 22**2), None)
            legal = hit in EDGES[state.index(".")]
            closer = legal and len(chip_plan(move(state,hit))) < len(chip_plan(state))
            yield state, name, x, y, legal, closer


if __name__ == "__main__":
    import sys
    import csv
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("state","policy","x","y","legal","closer"))
    writer.writerows(compare(sys.argv[1]))

