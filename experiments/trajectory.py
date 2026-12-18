"""Learn a shorter path from a historical gameplay trajectory. Development use only."""
from pathlib import Path
import json
import cv2
import numpy as np


def features(frame):
    im = cv2.resize(frame, (160,90), interpolation=cv2.INTER_AREA)
    return im.astype(np.float32)


def difference(a,b):
    d = np.abs(a-b)
    scene = d[7:77, 2:158]
    inv = d[80:88,46:114]
    return float(scene.mean()), float(inv.mean()), float((scene.max(axis=2)>55).mean())


def train(root, episode, limit=400):
    if episode not in range(1,10):
        raise ValueError("Only previously played development episodes are eligible")
    sessions=[]
    for path in root.glob('*.jsonl'):
        with path.open(encoding="utf-8-sig") as f:
            try:
                o=json.loads(f.readline()).get("observation",{})
            except ValueError:
                continue
        if o.get("episode")==episode and not o.get("simulated") and "frame" in o:
            sessions.append((o["timestamp"],path))
    states, taps, ids = [], [], []
    for _,path in sorted(sessions):
        prev=None
        lines = path.read_text(encoding='utf-8-sig').splitlines()
        for index, line in enumerate(lines):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                # An interrupted capture may leave an unfinished last event.
                if index == len(lines) - 1:
                    break
                raise
            if "observation" not in row:
                continue
            src,prev=prev,row["observation"]
            if not src or src.get("episode")!=episode:
                continue
            act=(prev.get("previous") or {}).get("action",{})
            if act.get("id")!=src["id"] or act.get("op")!="tap":
                continue
            w,h=src["size"]
            x,y=act["xy"]
            image=(root/src["frame"]).resolve()
            if not image.is_relative_to((root/"frames").resolve()):
                raise ValueError("Frame outside archive")
            b=cv2.imread(str(image))
            if b is None:
                continue
            states.append(features(b))
            taps.append([x/w,y/h])
            ids.append(src["id"])
            if len(states)>=limit:
                return np.array(states),np.array(taps),np.array(ids)
    return np.array(states),np.array(taps),np.array(ids)


def compress(states,taps,window=100):
    # Directed graph edges either replay an action or skip to an equivalent view.
    # Minimize replayed actions with dynamic programming over increasing time.
    n=len(states)
    cost=[0]*(n+1)
    steps=[0]*n
    for i in reversed(range(n)):
        options=[(1+cost[i+1],i)]
        for j in range(i+1,min(i+window,n)):
            if taps[j-1,1] > .88 and .26 < taps[j-1,0] < .73:
                continue
            if np.abs(states[i,80:88,46:114] - states[j,80:88,46:114]).mean() > .08:
                continue
            a,b,c=difference(states[i],states[j])
            if a<2.4 and b<.08 and c<.002:
                options.append((1+cost[j+1],j))
        cost[i],steps[i]=min(options,key=lambda v:(v[0],-v[1]))
    at=0
    while at<n:
        yield steps[at]
        at=steps[at]+1


def overlay_recovery(frame):
    """Only for a confirmed in-game HUD and a stalled trajectory."""
    b = cv2.resize(frame,(1600,900),interpolation=cv2.INTER_AREA)
    patch = b[207:480,638:962].astype(float)
    brown = np.mean((patch[:,:,2]>patch[:,:,0]+18) & (patch[:,:,2]<125))
    back = b[826:875,1452:1510].astype(float)
    if brown > .76:
        return (800/1600,405/900)
    if np.mean(back[:,:,0]-back[:,:,2]>60) > .25:
        return (1481/1600,850/900)
    return None


class VisualPath:
    def __init__(self, states, taps, ids):
        self.states,self.taps,self.ids=states,taps,ids
        self.plan=list(compress(states,taps))
        self.cursor=0
        self.recoveries=0

    def propose(self, frame):
        if self.cursor>=len(self.plan):
            return None
        state=features(frame)
        candidates=[]
        for j in range(self.cursor,min(len(self.plan),self.cursor+6)):
            idx=self.plan[j]
            scene,bar,area=difference(state,self.states[idx])
            if scene<10 and bar<11 and area<.075:
                candidates.append((scene+bar*.45+area*35+2*(j-self.cursor),j))
        if not candidates:
            # Animation or a missed handoff may leave us in the previous view.
            retries = getattr(self, "retries", {})
            for j in range(max(0,self.cursor-5),self.cursor):
                idx=self.plan[j]
                scene,bar,area=difference(state,self.states[idx])
                if scene<5 and bar<6 and area<.025 and retries.get(j,0)<2:
                    candidates.append((scene+bar*.5+area*35,j))
            if not candidates:
                return None
            j=min(candidates)[1]
            retries[j]=retries.get(j,0)+1
            self.retries=retries
        error,index=min(candidates)
        idx=self.plan[index]
        self.cursor=index+1
        return self.taps[idx],str(self.ids[idx]),error




# The normal live bridge can use this module without training during play.
_agent = None
_sid = None


def decide(obs, bgr):
    import os
    from bridge.schema import validate
    from bridge.sampling import hud_score
    global _agent, _sid
    if obs.get("split") != "probe" or obs.get("episode") not in range(1, 10):
        return None
    stop = {"op": "stop", "id": obs["id"]}
    sid = (obs["episode"], obs["id"].split("/")[0])
    if _sid != sid:
        model = os.environ.get("TRICKY_PATH_MODEL")
        if not model:
            raise ValueError("Set TRICKY_PATH_MODEL to a local development model")
        with np.load(model, allow_pickle=False) as data:
            if int(data["episode"]) != sid[0]:
                raise ValueError("Different episode in model file")
            _agent = VisualPath(data["states"], data["taps"], data["ids"])
        _sid = sid
    if hud_score(bgr) < .08:
        return stop
    match = _agent.propose(bgr)
    if match is None:
        if _agent.cursor == 0 or _agent.cursor >= len(_agent.plan) or _agent.recoveries >= 3:
            return stop
        norm = overlay_recovery(bgr)
        if norm is None:
            return stop
        _agent.recoveries += 1
        source, error = "overlay", None
    else:
        _agent.recoveries = 0
        norm, source, error = match
    xy = [round(float(v)*n) for v,n in zip(norm,obs["size"])]
    if norm[0]<.18 and norm[1]>.85:
        return stop
    action = dict(id=obs["id"], op="tap", xy=xy)
    validate(action,obs["id"],obs["size"])
    print("VISUAL_PATH",source,error,flush=True)
    return action


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=int, choices=range(1,10))
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=Path("data/live"))
    parser.add_argument("--limit", type=int, default=950)
    args = parser.parse_args()
    states,taps,ids = train(args.root,args.episode,args.limit)
    if not len(states):
        parser.error("No usable archived frames")
    with args.output.open("xb") as f:
        np.savez_compressed(f, episode=args.episode, states=states, taps=taps, ids=ids)
    print(len(states), "examples,",len(list(compress(states,taps))),"planned taps")
