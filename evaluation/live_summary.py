"""Presentation-ready performance metrics for `main.py live` JSONL sessions.

Computes per-session and aggregate metrics aligned with BLG521E evaluation:
  - Total taps, effective ("correct") taps, and hit rate (%)
  - Detailed click breakdown: scene/portal discoveries, item pickups, item-use taps,
    local interactive reveals, back/escape exits, and dead (no-effect) taps
  - Unique scenes discovered, inventory growth, policy mix, timing (sec/tap)
  - Train/eval split overlap validation and optional Markdown table export

Usage:
    python -m evaluation.live_summary data/live
    python -m evaluation.live_summary data/live/<session>.jsonl --markdown
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

from bridge.schema import CONFIG
from perception.screen import scene_distance


def _iter_rows(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                yield row


def transitions(path: Path) -> Iterator[Tuple[dict, dict, dict]]:
    """Yield (obs_before, action, obs_after) pairs with verified observation id continuity."""
    before = None
    for row in _iter_rows(path):
        now = row.get("observation")
        if now is None:
            continue
        prev = now.get("previous")
        if before and prev and prev.get("action", {}).get("id") == before.get("id"):
            yield before, prev["action"], now
        before = now


def _decode_fp(obs: dict) -> List[int]:
    sc = obs.get("scene")
    if not isinstance(sc, list) or not sc:
        return []
    return [int(v, 16) if isinstance(v, str) else int(v) for v in sc]


def _is_inventory_tap(xy: List[int], size: List[int]) -> bool:
    if not xy or len(xy) != 2 or not size or len(size) != 2:
        return False
    w, h = size
    bx, by, bw, bh = CONFIG["inventory_bar"]
    x0, y0 = round(bx * w / 1600), round(by * h / 900)
    x1, y1 = x0 + round(bw * w / 1600), y0 + round(bh * h / 900)
    return x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1


def _is_back_tap(xy: List[int], size: List[int]) -> bool:
    if not xy or len(xy) != 2 or not size or len(size) != 2:
        return False
    u = xy[0] / max(size[0] - 1, 1)
    v = xy[1] / max(size[1] - 1, 1)
    return 0.88 <= u <= 0.98 and 0.88 <= v <= 0.99


def classify_transition(before: dict, action: dict, after: dict) -> str:
    """Classify a single (obs_before, action, obs_after) transition into a presentation metric bucket.

    Buckets:
      - 'item_pickup'  : inventory grew on a gameplay tap
      - 'back_exit'    : circular Back button tap closed a close-up/modal
      - 'portal'       : opened a new scene/room/close-up
      - 'local_change' : meaningful local visual reveal (change >= 0.015, excluding cursor noise)
      - 'inventory_ui' : tapped inventory bar to select or return an item
      - 'non_tap'      : wait / stop / drag
      - 'dead'         : tap produced no meaningful game-state change
    """
    op = action.get("op")
    if op not in ("tap", "drag"):
        return "non_tap"

    xy = action.get("xy") or []
    size = before.get("size") or [1600, 900]
    change = float(after.get("previous", {}).get("change", 0.0))

    if _is_inventory_tap(xy, size):
        return "inventory_ui"

    inv_b = before.get("inventory") or []
    inv_a = after.get("inventory") or []
    fp_b = _decode_fp(before)
    fp_a = _decode_fp(after)
    scene_changed = (
        (len(fp_b) == len(fp_a) and len(fp_b) > 0 and scene_distance(fp_b, fp_a) > 0.028)
        or change >= 0.15
    )

    if _is_back_tap(xy, size):
        return "back_exit" if scene_changed else "dead"
    # Filter cursor-bleed just above the inventory bar (y within 35px of bar top) when change is tiny.
    bx, by, bw, _ = CONFIG["inventory_bar"]
    bar_x0, bar_y0 = round(bx * size[0] / 1600), round(by * size[1] / 900)
    bar_x1 = bar_x0 + round(bw * size[0] / 1600)
    cursor_bar_bleed = (
        len(xy) == 2 and bar_x0 - 20 <= xy[0] <= bar_x1 + 20 and xy[1] >= bar_y0 - 35 and change < 0.015
    )
    if len(inv_a) > len(inv_b) and not cursor_bar_bleed:
        return "item_pickup"
    if scene_changed:
        return "portal"
    # Threshold 0.015 filters out Tricky Doors' ~0.5% cursor-move and button-hover bevel noise.
    if change >= 0.015:
        return "local_change"
    return "dead"


def summarize_file(path: Path) -> dict:
    obs_list: List[dict] = []
    policies = Counter()
    ops = Counter()
    errors: List[str] = []
    preview_proposals = 0

    for row in _iter_rows(path):
        if "observation" in row:
            obs_list.append(row["observation"])
        if "proposal" in row:
            preview_proposals += 1
        if "decision" in row:
            policies[row.get("policy", "unknown")] += 1
            ops[row["decision"].get("op", "unknown")] += 1
        if "error" in row:
            errors.append(str(row["error"]))

    unique_fps: List[List[int]] = []
    for ob in obs_list:
        fp = _decode_fp(ob)
        if not fp:
            continue
        if not any(len(u) == len(fp) and scene_distance(u, fp) <= 0.028 for u in unique_fps):
            unique_fps.append(fp)

    trans = list(transitions(path))
    buckets = Counter(classify_transition(b, a, n) for b, a, n in trans)
    total_taps = sum(v for k, v in buckets.items() if k != "non_tap")
    # "Correct / effective" taps: state-advancing clicks (discoveries, pickups, local reveals, valid exits).
    correct_taps = (
        buckets["item_pickup"]
        + buckets["portal"]
        + buckets["local_change"]
        + buckets["back_exit"]
    )
    gameplay_taps = total_taps - buckets["inventory_ui"]
    hit_rate_pct = round(100.0 * correct_taps / gameplay_taps, 1) if gameplay_taps else 0.0

    # Legacy loose threshold (>=0.002) preserved alongside noise-filtered metrics.
    effective_raw = sum(
        1 for _, _, after in trans
        if float(after.get("previous", {}).get("change", 0.0)) >= 0.002
    )

    first = obs_list[0] if obs_list else {}
    last = obs_list[-1] if obs_list else {}
    inv_start = len(first.get("inventory") or [])
    inv_end = len(last.get("inventory") or [])
    max_inv = max((len(ob.get("inventory") or []) for ob in obs_list), default=0)

    t0 = first.get("timestamp")
    t1 = last.get("timestamp")
    duration_sec = round(float(t1 - t0), 1) if (t0 is not None and t1 is not None and t1 >= t0) else 0.0
    sec_per_tap = round(duration_sec / total_taps, 2) if total_taps else 0.0

    return {
        "file": str(path),
        "episode": first.get("episode"),
        "split": first.get("split"),
        "simulated": bool(first.get("simulated", False)),
        "observations": len(obs_list),
        "transitions": len(trans),
        "total_taps": total_taps,
        "gameplay_taps": gameplay_taps,
        "correct_taps": correct_taps,
        "dead_taps": buckets["dead"],
        "hit_rate_pct": hit_rate_pct,
        "click_breakdown": {
            "item_pickup": buckets["item_pickup"],
            "portal": buckets["portal"],
            "local_change": buckets["local_change"],
            "back_exit": buckets["back_exit"],
            "inventory_ui": buckets["inventory_ui"],
            "dead": buckets["dead"],
        },
        "effective_transitions": effective_raw,
        "effective_ratio": round(effective_raw / len(trans), 3) if trans else 0.0,
        "unique_scenes": len(unique_fps),
        "inventory_start": inv_start,
        "inventory_end": inv_end,
        "items_gained": max(0, max_inv - inv_start),
        "max_inventory_items": max_inv,
        "duration_sec": duration_sec,
        "sec_per_tap": sec_per_tap,
        "preview_proposals": preview_proposals,
        "policies": dict(policies),
        "ops": dict(ops),
        "errors": errors,
    }


def _policy_label(policies: Dict[str, int]) -> str:
    if any("vlm_agent" in k for k in policies):
        return "Hybrid VLM"
    if any("explorer_policy" in k for k in policies):
        return "Local CV/Search"
    return next(iter(policies.keys()), "unknown")


def summarize_targets(targets: List[Path]) -> dict:
    files: List[Path] = []
    for t in targets:
        if t.is_dir():
            files.extend(sorted(t.glob("*.jsonl")))
        elif t.is_file():
            files.append(t)
    sessions = [summarize_file(p) for p in files]
    split_episodes: Dict[str, List[int]] = {}
    for s in sessions:
        sp = s.get("split")
        ep = s.get("episode")
        if sp and ep is not None and not s.get("simulated"):
            split_episodes.setdefault(sp, [])
            if ep not in split_episodes[sp]:
                split_episodes[sp].append(ep)
    overlap = sorted(set(split_episodes.get("train", [])) & set(split_episodes.get("eval", [])))

    live_apply = [s for s in sessions if not s["simulated"] and s["total_taps"] > 0]
    agg_taps = sum(s["gameplay_taps"] for s in live_apply)
    agg_correct = sum(s["correct_taps"] for s in live_apply)
    return {
        "session_count": len(sessions),
        "live_apply_sessions": len(live_apply),
        "aggregate_gameplay_taps": agg_taps,
        "aggregate_correct_taps": agg_correct,
        "aggregate_hit_rate_pct": round(100.0 * agg_correct / agg_taps, 1) if agg_taps else 0.0,
        "train_eval_overlap": overlap,
        "split_episodes": {k: sorted(v) for k, v in split_episodes.items()},
        "sessions": sessions,
    }


def summarize_target(target: Path) -> dict:
    return summarize_targets([target])


def format_markdown(summary: dict) -> str:
    """Format session metrics as a clean Markdown table ready for presentation slides."""
    lines = [
        "| Bölüm | Model | Split | Oynanış Tık | Doğru Tık | İsabet (%) | Sahne | Portal | Eşya + | Yerel Etki | Geri | Boş Tık | Süre (sn) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summary["sessions"]:
        if s["total_taps"] == 0:
            continue
        cb = s["click_breakdown"]
        ep = f"Ep {s['episode']}" if s["episode"] is not None else "-"
        model = _policy_label(s.get("policies") or {})
        lines.append(
            f"| {ep} | {model} | {s['split']} | {s['gameplay_taps']} | {s['correct_taps']} | "
            f"{s['hit_rate_pct']:.1f}% | {s['unique_scenes']} | {cb['portal']} | "
            f"{cb['item_pickup']} | {cb['local_change']} | {cb['back_exit']} | "
            f"{cb['dead']} | {s['duration_sec']:.1f} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarize Tricky Doors live JSONL performance metrics.")
    parser.add_argument("targets", nargs="*", default=["data/live"], help="One or more JSONL files or directories")
    parser.add_argument("--markdown", action="store_true", help="Print Markdown table for slides")
    args = parser.parse_args()
    res = summarize_targets([Path(t) for t in args.targets])
    if args.markdown:
        print(format_markdown(res))
    else:
        print(json.dumps(res, indent=2, ensure_ascii=False))
