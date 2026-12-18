"""Local visual model adapter. One frame and one ID-bound response at a time."""
from pathlib import Path
import json
import cv2
from bridge.schema import validate

def decide(obs,bgr):
    session,step = obs['id'].split('/')
    root = Path("data/live/external") / session
    root.mkdir(parents=True,exist_ok=True)
    image = root/'current.png'
    image.write_bytes(cv2.imencode('.png',bgr)[1].tobytes())
    (root/'obs.json').write_text(json.dumps(obs),encoding='utf-8')
    (root/'preview.jpg').write_bytes(cv2.imencode('.jpg',cv2.resize(bgr,(640,360),interpolation=cv2.INTER_AREA))[1].tobytes())
    print("OBS",obs['id'],flush=True)
    try:
        command = input().strip()
    except EOFError:
        command = 'stop'
    if command=='stop':
        return dict(id=obs['id'], op='stop')
    response = json.loads(command)
    validate(response,obs['id'],obs['size'])
    return response
