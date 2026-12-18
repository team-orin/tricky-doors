"""Novelty sampling relative to a known room. No policy instructions from outside the game."""
import cv2, numpy as np, json
from pathlib import Path

def features(b):
    return cv2.resize(b,(100,56),interpolation=cv2.INTER_AREA).astype('float32')

def distance(a,b):
    return np.mean(abs(a[5:48]-b[5:48]))

def choose_targets(frame, past, regions=(), blacklist=(), radius=28, limit=36):
    """Select local maxima of corner response, masked by nearest visited point."""
    image=cv2.resize(frame,(800,450),interpolation=cv2.INTER_AREA)
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    detail=cv2.cornerMinEigenVal(gray,5)
    scores=cv2.GaussianBlur(detail,(13,13),3)
    scores=np.sqrt(scores/(scores.max()+1e-6))+.15
    mask=np.zeros_like(gray)
    for x,y,r,b in regions or [(14,50,780,378)]:
        mask[y:b,x:r]=1
    for x,y,r,b in blacklist:
        mask[y:b,x:r]=0
    mask[:45]=mask[381:]=0
    scores*=mask
    for x,y in past:
        cv2.circle(scores,(x,y),radius,0,-1)
    result=[]
    for _ in range(limit):
        _,val,_,point=cv2.minMaxLoc(scores)
        if val<=0:break
        cv2.circle(scores,point,radius,0,-1)
        result.append(point)
    return result

def history(folder,ref):
    seen=[]
    for line in (folder/'actions.jsonl').read_text().splitlines():
        row=json.loads(line)
        if len(row['action'])!=2:continue
        before=cv2.imread(str(folder/("%04d.jpg"%(row['frame']-1))),cv2.IMREAD_REDUCED_COLOR_8)
        if distance(features(before),features(ref))<8:
            seen.append(tuple(row['action']))
    return seen

if __name__=='__main__':
    folder=Path('work/park')
    ref=cv2.imread(str(folder/'0268.jpg'))
    seen=history(folder,ref)
    plan=choose_targets(ref,seen,blacklist=[(50,217,200,310),(315,200,453,303),(589,180,680,263),(685,226,762,290),(430,159,516,199)],radius=32,limit=50)
    b=cv2.resize(ref,(800,450))
    for group,col in [(seen,(0,80,255)),(plan,(0,255,180))]:
        for xy in group:cv2.circle(b,xy,6,col,2)
    cv2.imwrite('work/map.jpg',b)
    print(' '.join('%d,%d'%xy for xy in plan))
