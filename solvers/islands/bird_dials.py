"""Infer dial values from radial pointer brightness, then try small count hypotheses."""
import cv2,numpy as np
from math import sin,cos,pi
from itertools import product
def point(i,n,r=28):
    a=(n-1)*2*pi/9
    return round(278+124*i+r*sin(a)),round(236-r*cos(a))
def read(frame):
    b=cv2.resize(frame,(800,450),interpolation=cv2.INTER_AREA)
    values=[]
    for i in range(3):
        scores=[]
        for n in range(1,10):
            x,y=point(i,n,29)
            scores.append(b[y-2:y+3,x-2:x+3].mean())
        values.append(int(np.argmax(scores))+1)
    return tuple(values)
def order(start,minimum=1,maximum=5):
    remaining=set(product(range(minimum,maximum+1),repeat=3))
    remaining.discard(start)
    while remaining:
        def rank(s):
            return (max(s),sum(a!=b for a,b in zip(start,s)),len(s)-len(set(s)),sum(s),s)
        start=min(remaining,key=rank)
        remaining.remove(start)
        yield start
