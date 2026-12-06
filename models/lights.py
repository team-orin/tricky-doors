from perception.minigame_parsers import parse_lights, cell_center
from solvers import REGISTRY

def locate(obs, bgr):
    # Tanınırsa ((x,y,w,h), satır, sütun) döndürün.
    return None

def decide(obs, bgr):
    config = locate(obs, bgr)
    if config is None:
        return None
    board, rows, cols = config
    state = parse_lights(bgr, board, rows, cols)
    moves = REGISTRY["lights"](state)
    if not moves:
        return {"op": "stop", "id": obs["id"]}
    r, c = moves[0]
    xy = cell_center(board, rows, cols, r, c)
    return {"op": "tap", "id": obs["id"], "xy": list(xy)}
