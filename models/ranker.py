"""Visual saliency + online logistic bandit + session novelty candidate ranker.

Course methods (BLG521E):
  - Feature extraction: 6-dim visual affordance vector (Lab contrast, Sobel edge,
    Shi-Tomasi corner density, HSV saturation, luminance contrast, spatial prior).
  - Online Machine Learning (Week 9) & Contextual Bandit (Week 3): online
    L2-regularized logistic SGD updates feature weights from real tap outcomes
    (frozen during `eval` split to keep train/eval strictly separated).
  - Optional VLM semantic prior when `TRICKY_VLM=1`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np

Point = Tuple[int, int]

_ROOT = Path(__file__).resolve().parent.parent
_WEIGHTS_PATH = _ROOT / "data" / "live" / "affordance_weights.json"
_PRIOR_W = np.array([0.35, 0.28, 0.30, 0.15, 0.17, 0.30], dtype=np.float64)


class OnlineAffordanceModel:
    """Online L2-regularized logistic scorer over 6 visual affordance cues."""

    def __init__(self, weights_path: Path = _WEIGHTS_PATH):
        self.weights_path = weights_path
        self.w = _PRIOR_W.copy()
        self.bias = 0.0
        self.updates = 0
        self._load()

    def _load(self) -> None:
        if not self.weights_path.is_file():
            return
        try:
            data = json.loads(self.weights_path.read_text(encoding="utf-8"))
            w = np.asarray(data.get("w", []), dtype=np.float64)
            if w.shape == _PRIOR_W.shape and np.isfinite(w).all():
                self.w = w
                self.bias = float(data.get("bias", 0.0))
                self.updates = int(data.get("updates", 0))
        except Exception:
            pass

    def save(self) -> None:
        try:
            self.weights_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "w": [round(float(v), 6) for v in self.w],
                "bias": round(float(self.bias), 6),
                "updates": int(self.updates),
            }
            self.weights_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            pass

    def predict(self, feats: np.ndarray) -> np.ndarray:
        if feats.size == 0:
            return np.empty((0,), dtype=np.float64)
        return feats @ self.w + self.bias

    def update(self, feat: np.ndarray, reward: float, lr: float = 0.08, reg: float = 0.02, persist: bool = True) -> None:
        x = np.asarray(feat, dtype=np.float64)
        if x.shape != _PRIOR_W.shape or not np.isfinite(x).all():
            return
        logit = float(np.clip(np.dot(self.w, x) + self.bias, -12.0, 12.0))
        prob = 1.0 / (1.0 + np.exp(-logit))
        err = float(reward) - prob
        # Pull gently toward _PRIOR_W so small sample sizes cannot collapse feature weights.
        self.w = np.clip(self.w + lr * (err * x - reg * (self.w - _PRIOR_W)), -1.5, 2.5)
        self.bias = float(np.clip(self.bias + lr * 0.25 * err, -1.0, 1.0))
        self.updates += 1
        if persist:
            self.save()


AFFORDANCE_MODEL = OnlineAffordanceModel()

# Session-scoped novelty memory (automatically resets on new session id).
_STATE: Dict[str, object] = {
    "session": None,
    "visits": {},       # scene_key -> [(x, y), ...]
    "vlm_cache": {},    # scene_key -> [(x, y, label), ...]
    "advisor": None,
    "advisor_init": False,
}


def _sync_session(obs: dict) -> None:
    obs_id = obs.get("id", "")
    session = obs_id.split("/")[0] if "/" in obs_id else obs_id
    if _STATE["session"] != session:
        _STATE["session"] = session
        _STATE["visits"] = {}
        _STATE["vlm_cache"] = {}


def _scene_key(obs: dict) -> Tuple[str, ...]:
    sc = obs.get("scene")
    return tuple(sc[:32]) if isinstance(sc, list) else ()


def _get_advisor():
    """Lazily initialize optional VLM advisor only when TRICKY_VLM=1 is set."""
    if _STATE["advisor_init"]:
        return _STATE["advisor"]
    _STATE["advisor_init"] = True
    flag = os.getenv("TRICKY_VLM", "").strip().lower()
    if flag not in ("1", "true", "yes", "on"):
        return None
    try:
        from vlm.advisor import Advisor
        model = os.getenv("TRICKY_VLM_MODEL", "qwen2.5vl:7b")
        base_url = os.getenv("TRICKY_VLM_URL") or (
            None if os.getenv("OPENAI_API_KEY") else "http://localhost:11434/v1"
        )
        _STATE["advisor"] = Advisor(model=model, base_url=base_url)
    except Exception:
        _STATE["advisor"] = None
    return _STATE["advisor"]


def _vlm_points(obs: dict, rgb: np.ndarray, key: Tuple[str, ...]) -> List[Tuple[int, int, str]]:
    advisor = _get_advisor()
    if advisor is None:
        return []
    cache = _STATE["vlm_cache"]
    if key in cache:
        return cache[key]
    try:
        bgr = rgb[:, :, ::-1].copy()
        pts = advisor.suggest_hotspots(bgr, k=10)
    except Exception:
        pts = []
    cache[key] = pts
    return pts


def extract_features(rgb: np.ndarray, points: Sequence[Sequence[int]]) -> np.ndarray:
    """Compute a 6-dim visual affordance feature vector for each candidate point.

    Features:
      0. Center-surround CIELAB color contrast (object vs. local background)
      1. Local Sobel edge / structure density (doors, drawers, frames)
      2. Local Shi-Tomasi corner density (keyholes, keys, handles, latches, switches)
      3. HSV saturation distinctiveness (colored / glowing collectible objects)
      4. Local luminance contrast (metallic glints & dark vents/holes)
      5. Mild spatial framing prior (favors reachable gameplay interior)
    """
    h, w = rgb.shape[:2]
    n = len(points)
    if n == 0:
        return np.empty((0, 6), dtype=np.float64)

    scale = min(1.0, 320.0 / max(w, 1))
    sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
    small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)

    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    fine = cv2.GaussianBlur(lab, (5, 5), 0)
    broad = cv2.GaussianBlur(lab, (31, 31), 0)
    contrast_map = np.linalg.norm(fine - broad, axis=2)

    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_map = cv2.GaussianBlur(np.hypot(gx, gy), (11, 11), 0)

    corners = cv2.cornerMinEigenVal(gray, blockSize=3, ksize=3)
    corner_map = cv2.GaussianBlur(np.sqrt(np.maximum(corners, 0.0)), (11, 11), 0)

    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV).astype(np.float32)
    sat_map = cv2.GaussianBlur(hsv[:, :, 1], (11, 11), 0)

    luma_fine = cv2.GaussianBlur(gray, (5, 5), 0)
    luma_broad = cv2.GaussianBlur(gray, (29, 29), 0)
    luma_map = np.abs(luma_fine - luma_broad)

    def _norm(m: np.ndarray) -> np.ndarray:
        mu, sd = float(m.mean()), float(m.std())
        return np.tanh((m - mu) / (2.0 * sd + 1e-3))

    c_n = _norm(contrast_map)
    e_n = _norm(edge_map)
    k_n = _norm(corner_map)
    s_n = _norm(sat_map)
    l_n = _norm(luma_map)

    rad = max(3, int(round(min(sw, sh) * 0.045)))
    feats = np.zeros((n, 6), dtype=np.float64)
    for i, pt in enumerate(points):
        px, py = int(pt[0]), int(pt[1])
        sx = int(np.clip(round(px * scale), 0, sw - 1))
        sy = int(np.clip(round(py * scale), 0, sh - 1))
        x0, x1 = max(0, sx - rad), min(sw, sx + rad + 1)
        y0, y1 = max(0, sy - rad), min(sh, sy + rad + 1)

        u = px / max(w - 1, 1)
        v = py / max(h - 1, 1)
        spatial = -((u - 0.5) ** 2 + 1.4 * (v - 0.48) ** 2)

        feats[i, 0] = float(c_n[y0:y1, x0:x1].mean())
        feats[i, 1] = float(e_n[y0:y1, x0:x1].mean())
        feats[i, 2] = float(k_n[y0:y1, x0:x1].mean())
        feats[i, 3] = float(s_n[y0:y1, x0:x1].mean())
        feats[i, 4] = float(l_n[y0:y1, x0:x1].mean())
        feats[i, 5] = float(spatial)
    return feats


def visual_scores(rgb: np.ndarray, points: Sequence[Sequence[int]], model: Optional[OnlineAffordanceModel] = None) -> np.ndarray:
    """Score candidate points using the learned (or prior) 6-feature visual affordance model."""
    feats = extract_features(rgb, points)
    m = model or AFFORDANCE_MODEL
    # Online reward is sparse. Retain a fixed visual prior for candidate ordering.
    # Keep raw model predictions unchanged for SGD and calibration.
    return 0.8 * m.predict(feats) + 0.2 * (feats @ _PRIOR_W)


def score(obs, rgb) -> Optional[List[float]]:
    """Score each candidate in `obs['candidates']` using visual saliency, novelty, and optional VLM."""
    if not isinstance(obs, dict) or rgb is None or not isinstance(rgb, np.ndarray) or rgb.ndim != 3:
        return None
    points = obs.get("candidates") or []
    if not points:
        return None
    if float(rgb.std()) < 1.0:
        return None

    _sync_session(obs)
    key = _scene_key(obs)
    visits = _STATE["visits"]
    prev = obs.get("previous")
    if isinstance(prev, dict) and isinstance(prev.get("action"), dict):
        act = prev["action"]
        if act.get("op") == "tap" and isinstance(act.get("xy"), (list, tuple)) and len(act["xy"]) == 2:
            visits.setdefault(key, []).append((int(act["xy"][0]), int(act["xy"][1])))

    h, w = rgb.shape[:2]
    s = visual_scores(rgb, points)

    # Optional VLM semantic prior (Gaussian bonus near VLM-suggested objects).
    vlm_pts = _vlm_points(obs, rgb, key)
    if vlm_pts:
        sigma = 0.08 * min(w, h)
        inv2s2 = 1.0 / (2.0 * sigma * sigma + 1e-6)
        for i, (px, py) in enumerate(points):
            best_bonus = 0.0
            for rank, (vx, vy, _) in enumerate(vlm_pts):
                d2 = (px - vx) ** 2 + (py - vy) ** 2
                weight = 2.0 * (0.92 ** rank)
                best_bonus = max(best_bonus, weight * float(np.exp(-d2 * inv2s2)))
            s[i] += best_bonus

    # Session novelty penalty: strongly discourage repeating already-tapped regions.
    tried = visits.get(key, [])
    if tried:
        radius = 0.06 * min(w, h)
        r2 = radius * radius
        for i, (px, py) in enumerate(points):
            hits = sum(1 for tx, ty in tried if (px - tx) ** 2 + (py - ty) ** 2 <= r2)
            if hits:
                s[i] -= 10.0 * hits

    return [float(v) for v in s]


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
    xy = [int(points[i][0]), int(points[i][1])]
    return {"op": "tap", "id": obs["id"], "xy": xy}

