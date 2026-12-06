"""Deterministic wiring example. Only acts in the simulated room."""
def decide(obs, bgr):
    if not obs.get("simulated") or not obs["candidates"]:
        return None
    return {"id": obs["id"], "op": "tap", "xy": obs["candidates"][0]}
