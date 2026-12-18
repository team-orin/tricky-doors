"""Goal-directed item use at the frozen window in Locked Apartment."""
from collections import deque
import cv2
import numpy as np

# Positive preconditions, add effects, delete effects.
RULES = {
    "key": ({"key","thawed"}, {"open"}, {"key"}),
    "kettle": ({"kettle","exposed"}, {"thawed"}, {"kettle"}),
    "knife": ({"knife","frozen"}, {"exposed"}, {"knife","frozen"}),
}

def plan(facts, goal="open", rules=RULES):
    todo = deque([(frozenset(facts),[])])
    seen = set()
    while todo:
        state,path = todo.popleft()
        if goal in state:
            return path
        if state in seen:
            continue
        seen.add(state)
        for action,(need,add,remove) in rules.items():
            if need <= state:
                todo.append(((state-remove)|add,path+[action]))
    return None

ICONS = {
    "knife":[35,44,49,16,26,37,16,26,36,24,33,40,54,65,77,17,29,42,16,26,37,16,27,39,23,42,68],
    "key":[34,47,53,29,42,51,16,26,36,40,46,52,76,77,83,26,34,44,16,26,37,20,28,38,58,55,62],
    "kettle":[17,26,34,29,37,54,18,27,39,21,28,40,51,61,125,48,67,121,22,30,45,13,18,55,32,42,82],
}

def observe(b):
    profile = cv2.resize(b[110:170,210:427],(12,1),interpolation=cv2.INTER_AREA).mean(axis=2)
    if np.abs(profile-[123,141,101,143,97,133,89,125,92,124,99,115]).mean()>12:
        return None
    inventory = {}
    for x in (208,245,283):
        a = cv2.resize(b[320:352,x-16:x+16],(3,3),interpolation=cv2.INTER_AREA).astype(float).flatten()
        error,name = min((np.abs(a-v).mean(),k) for k,v in ICONS.items())
        if error<6:
            inventory[name] = x
    ice = b[115:153,310:359].astype(float)
    amount = int((ice[:,:,0]-ice[:,:,2]>28).sum())
    return inventory,amount

def decide(obs,bgr):
    if obs.get('episode')!=1:
        return None
    b = cv2.resize(bgr,(640,360),interpolation=cv2.INTER_AREA)
    # The exit is a bright rectangle above the washer once the window opens.
    light = b[65:110,422:490].min(axis=2)>215
    if light.mean()>.35 and b[140:215,370:406].mean()>80 and b[30:70,340:400].mean()<70:
        yy,xx = np.where(light)
        w,h = obs["size"]
        return dict(id=obs["id"],op="tap",xy=[round((422+float(xx.mean()))*w/640),
                                             round((65+float(yy.mean()))*h/360)])
    state = observe(b)
    if state is None:
        return None
    items,blue = state
    w,h = obs['size']
    def xy(x,y):
        return [round(x*w/640),round(y*h/360)]
    previous = (obs.get('previous') or {}).get('action',{})
    if previous.get('op')=='tap' and previous['xy'] in [xy(x,336) for x in (208,245,283)]:
        return dict(id=obs['id'],op='tap',xy=xy(334,110))
    stage = 'frozen' if blue>210 else 'exposed' if 'kettle' in items else 'thawed'
    path = plan(set(items)|{stage})
    if not path:
        return dict(id=obs['id'],op='stop')
    return dict(id=obs['id'],op='tap',xy=xy(items[path[0]],336))
