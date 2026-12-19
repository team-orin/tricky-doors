"""Recompute decisions from development frames without a Steam connection."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from models import apartment, escape, wheel
from bridge.schema import validate

def replay(directory, delay=None):
    directory = Path(directory)
    rows = json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    if not rows:
        raise ValueError("Empty manifest")
    for i,row in enumerate(rows):
        frame = cv2.imdecode(np.frombuffer((directory/row['image']).read_bytes(),np.uint8),1)
        obs = row['obs']
        policy = {'window':escape,'wheel':wheel}.get(row['group'],apartment)
        from evaluation.metrics import call_policy
        actual = call_policy(policy.__name__, policy.decide, obs, frame)
        validate(actual,obs['id'],obs['size'])
        if actual != row['action']:
            raise ValueError(f"Decision changed at {i}: {actual}")
        print(i+1,row['info'],actual['xy'])
        if delay is not None:
            view = cv2.resize(frame,(1280,720))
            pos = tuple(round(v*t/s) for v,t,s in zip(actual['xy'],(1280,720),obs['size']))
            cv2.circle(view,pos,23,(0,255,255),4)
            cv2.putText(view,row['info'],(28,55),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,255),2)
            cv2.imshow('Team Orin',view)
            if cv2.waitKey(delay)==27:
                cv2.destroyAllWindows()
                return
    if delay is not None:
        cv2.destroyAllWindows()
    print(f"{len(rows)} decisions reproduced (development frames).")

def add_command(commands):
    p=commands.add_parser('demo',help='Recompute decisions on local game frames')
    p.add_argument('directory',type=Path)
    p.add_argument('--show',type=int,metavar='MS',help='Display each decision for MS, 0 for manual advance')
    p.set_defaults(f=lambda a:replay(a.directory,a.show))
