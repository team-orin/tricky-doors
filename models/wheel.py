from functools import lru_cache
from solvers.wiring import CENTERS, solve
import cv2
import numpy as np
PATTERNS = 'rbbr yygg bbyy b..b ggrr yybb rgrg rggr ..yy grrg bgbg rr.. bggb gygy ybby grgr gbgb gbbg'.split()

def read(frame):
    b = cv2.resize(frame,(1600,900))
    hsv = cv2.cvtColor(b,cv2.COLOR_BGR2HSV)
    out=[]
    for x,y in CENTERS:
        key=''
        for dx,dy in ((0,-1),(1,0),(0,1),(-1,0)):
            u,v=x+dx*48,y+dy*48
            roi=hsv[v-7:v+8,u-7:u+8]
            h,s,t=cv2.split(roi)
            colors=np.where((s>130)&(t>60),np.select([(h<8)|(h>165),(h>14)&(h<36),(h>39)&(h<80),(h>103)&(h<145)],[1,2,3,4],0),0)
            counts=np.bincount(colors.flatten(),minlength=5)[1:]
            key+='rygb'[counts.argmax()] if counts.max()>36 else '.'
        out.append(key)
    return out

@lru_cache(maxsize=1)
def target():
    return solve()

def layout(frame):
    patterns = read(frame)
    # Exposed brass on unused ports can look yellow.
    state = []
    for key in patterns:
        matches = [i for i,p in enumerate(PATTERNS)
                   if all(a==b or (a=='.' and b=='y') for a,b in zip(p,key))]
        if len(matches)!=1:
            return None
        state.append(matches[0])
    return state if len(set(state))==len(CENTERS) else None

def exchange(state,goal):
    for i,wanted in enumerate(goal):
        if state[i]!=wanted:
            return i,state.index(wanted)
    return None

def decide(obs,bgr):
    if obs.get('episode')!=2:
        return None
    state = layout(bgr)
    if not state:
        return None
    pair = exchange(state,target())
    if not pair:
        return dict(id=obs['id'],op='stop')
    w,h = obs['size']
    def xy(i):
        x,y = CENTERS[i]
        return [round(x*w/1600),round(y*h/900)]
    a,b=map(xy,pair)
    prev=(obs.get('previous') or {}).get('action',{})
    return dict(id=obs['id'],op='tap',xy=b if prev.get('xy')==a else a)

