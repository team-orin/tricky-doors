import json
from pathlib import Path

CONFIG = json.loads(Path(__file__).with_name("layout.json").read_text("utf-8"))


def normalized(xy, size):
    return [float(xy[0])/(size[0]-1), float(xy[1])/(size[1]-1)]


def pixels(u, v, size):
    if not (0 <= u <= 1 and 0 <= v <= 1):
        raise ValueError("Expected normalized coordinates")
    return [int(round(u * (size[0]-1))), int(round(v * (size[1]-1)))]


def reserved(x, y, size):
    x, y = x * 1600 // size[0], y * 900 // size[1]
    return any(a <= x <= b and c <= y <= d
               for a,c,b,d in CONFIG["reserved"])


def validate(action, obs_id, size):
    if not isinstance(action, dict) or action.get("id") != obs_id:
        raise ValueError("Missing or stale observation id")
    op = action.get("op")
    fields = {"tap": ["xy"], "drag": ["xy", "to"], "wait": [], "stop": []}
    if op not in fields or set(action) != {"op", "id", *fields[op]}:
        raise ValueError("Invalid action schema")
    args = []
    for field in fields[op]:
        p = action[field]
        if not isinstance(p, (list, tuple)) or len(p) != 2 or any(
                type(v) is not int or not 0 <= v < limit
                for v, limit in zip(p, size)):
            raise ValueError("Expected integer window pixels")
        if reserved(*p, size):
            raise ValueError("Reserved hint area")
        args.extend(p)
    return op, args
