"""Visual puzzle policies for the Steam Locked Apartment development episode."""
from solvers.chips import chip_plan, EDGES, CROSSED
import cv2
import numpy as np
from solvers.queens import solve

# Board corners are calibration data, not queen locations.
H = cv2.getPerspectiveTransform(np.float32([[0,0],[8,0],[8,8],[0,8]]),
                               np.float32([[158,64],[487,76],[486,277],[85,261]]))
def center(cell):
    c,r = cell
    x,y,z = H @ [c-.5,r-.5,1]
    return round(float(x/z)),round(float(y/z))

def board_score(b):
    values = []
    for r in range(1,9):
        for c in range(1,9):
            x,y = center((c,r))
            values.append(((-1)**(r+c+1))*float(b[y-5:y+6,x-15:x+16].mean()))
    return np.mean(values)

SLOTS = [(224,60),(411,59),(500,155),(411,249),(224,249),(135,155)]
def read_chips(frame):
    hsv = cv2.cvtColor(cv2.resize(frame,(640,360)),cv2.COLOR_BGR2HSV)
    labels = []
    for x,y in SLOTS:
        tile = hsv[y-14:y+14,x-14:x+14]
        hues = tile[:,:,0][(tile[:,:,1]>90)&(tile[:,:,2]>148)]
        if len(hues)<90:
            labels.append('.')
        else:
            hue = float(np.median(hues))
            labels.append(min({'P':142,'B':104,'O':10,'G':60,'Y':30}.items(),
                              key=lambda item:abs(item[1]-hue))[0])
    return ''.join(labels) if set(labels)==set('GBY.OP') else None


def feature(b,cell):
    x,y=center(cell)
    return cv2.resize(b[y-39:y+8,x-14:x+14],(3,5),interpolation=cv2.INTER_AREA).astype(float).flatten()

def scores(b,prototypes):
    return sorted((round(float(np.min(np.mean(abs(prototypes-feature(b,(c,r))),axis=1))),1),(c,r))
                  for c in range(1,9) for r in range(1,9))

from pathlib import Path
from solvers import copper

PROTOTYPES = np.loadtxt(Path(__file__).with_name("queens.csv"), delimiter=",")
FIXED = {1:4, 7:7}

def queen_step(b):
    """White selection halo identifies the source on the second turn."""
    ranks = scores(b,PROTOTYPES)
    occupied = {p for d,p in ranks if d<8}
    selected = None
    if len(occupied)==7:
        def halo(cell):
            x,y = center(cell)
            return int((b[y-54:y+9,x-19:x+19].min(axis=2)>135).sum())
        selected = max((p for _,p in ranks if p not in occupied),key=halo)
        if halo(selected)>100:
            occupied.add(selected)
    if len(occupied)!=8 or not set(FIXED.items())<=occupied:
        return None
    answer = solve(FIXED, occupied)
    if not answer:
        return None
    target = set(enumerate(answer,1))
    if occupied==target:
        from evaluation.metrics import emit
        emit("Goals", puzzle="queens", evidence="board_match")
        return None
    if selected:
        if selected in target:
            return None
        dst = min(target-occupied,key=lambda p:(p[0]!=selected[0],abs(p[1]-selected[1]),p))
        x,y = center(dst)
        if dst[0]==selected[0] and selected[1]-dst[1] in (1,2):
            x += 16
        return x,y
    src = min(occupied-target,key=lambda p:(p[0] not in FIXED,p))
    x,y = center(src)
    return x,y-9

def chip_edges(b):
    """The crossed layout has a horizontal rail between both lower slots."""
    strip = b[245:254, 289:345]
    return CROSSED if np.median(strip.min(axis=2)) > 100 else EDGES


def choose(bgr):
    b = cv2.resize(bgr,(640,360), interpolation=cv2.INTER_AREA)
    if board_score(b)>22:
        return 'queens',queen_step(b)
    state = read_chips(b)
    if state:
        try:
            path = chip_plan(state, edges=chip_edges(b))
        except ValueError:
            return "chips", None
        from evaluation.metrics import current, emit
        if not path:
            emit("Goals", puzzle="chips", evidence="board_match")
        elif current():
            from solvers.chips import move
            current().expected_chip = (current().step, move(state, path[0], chip_edges(b)))
        return 'chips',SLOTS[path[0]] if path else None
    grid = copper.read_grid(b)
    if grid:
        return 'copper',copper.next_move(b,grid)
    return None,None


def decide(obs,bgr):
    if obs.get('episode') not in (None,1):
        return None
    from evaluation.metrics import puzzle
    name,point = choose(bgr)
    puzzle(name)
    if not name:
        return None
    if not point:
        return dict(id=obs['id'],op='stop')
    w,h = obs['size']
    x,y = point
    return dict(id=obs['id'],op='tap',xy=[round(x*w/640),round(y*h/360)])

def verify_chip(run, after):
    """An unreadable or transitioning board provides no evidence of success."""
    from solvers.chips import GOAL
    step, expected = getattr(run, "expected_chip", (None, None))
    if step != run.step:
        return
    observed = read_chips(cv2.resize(after,(640,360),interpolation=cv2.INTER_AREA))
    if observed == expected:
        run.context["verified"] = "success"
        if observed == GOAL:
            run.add("Goals", puzzle="chips", evidence="board_match")
