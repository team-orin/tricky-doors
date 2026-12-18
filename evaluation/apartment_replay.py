"""Re-evaluate the published apartment puzzle decisions without controlling the game."""
import csv
import os
from pathlib import Path

import cv2
from models import apartment, explorer_policy
from solvers.chips import chip_plan, move


def compare(folder):
    os.environ.update(TRICKY_NO_PERSIST="1", TRICKY_VLM="0")
    with (folder / "clicks.csv").open(encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            frame = cv2.imread(str(folder / "frames" / row["file"]))
            if frame is None:
                raise ValueError(row["file"])
            puzzle, xy = apartment.choose(frame)
            if puzzle != row["puzzle"] or xy != (int(row["x"]), int(row["y"])):
                raise ValueError(f"Decision mismatch on {row['file']}")
            if puzzle != "chips":
                continue
            state = apartment.read_chips(cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA))
            edges = apartment.chip_edges(cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA))
            h, w = frame.shape[:2]
            obs = dict(id="offline/0", episode=1, size=[w, h], simulated=True, previous=None)
            explorer_policy.reset_state()
            alt = explorer_policy.decide(obs, frame) or {}
            x, y = alt.get("xy", (-999, -999))
            for method, (a, b) in [("explorer", (x*640/w, y*360/h)), ("bfs", xy)]:
                slot = next((i for i, (cx, cy) in enumerate(apartment.SLOTS)
                             if (cx-a)**2 + (cy-b)**2 <= 22**2), None)
                legal = slot in edges[state.index(".")]
                distance = len(chip_plan(state, edges=edges))
                closer = legal and len(chip_plan(move(state, slot, edges), edges=edges)) < distance
                yield row["file"], state, distance, method, round(a), round(b), int(legal), int(closer)


if __name__ == "__main__":
    import sys
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("file", "board", "distance", "method", "x", "y", "legal", "closer"))
    writer.writerows(compare(Path(sys.argv[1])))

