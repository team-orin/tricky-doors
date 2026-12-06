import numpy as np

def score(obs, rgb):
    # Kendi modelinizin skor vektörünü döndürün.
    return None

def decide(obs, bgr):
    points = obs["candidates"]
    if not points:
        return None
    rgb = bgr[:, :, ::-1].copy()
    values = score(obs, rgb)
    if values is None:
        return None
    s = np.asarray(values, dtype=float)
    if s.shape != (len(points),) or not np.isfinite(s).all():
        raise ValueError("Invalid candidate scores")
    i = int(s.argmax())
    return {"op": "tap", "id": obs["id"], "xy": points[i]}
