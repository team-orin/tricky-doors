"""Course score from manual menu readings, one independent result per target."""
import argparse
import json
from pathlib import Path
from statistics import mean


def score(records, targets=None):
    if not isinstance(records, list):
        raise ValueError("Expected a JSON array")
    development = set()
    eligible = {}
    for row in records:
        if not isinstance(row, dict):
            raise ValueError("Expected an episode record")
        episode, value = row.get("episode"), row.get("percent")
        if (type(episode) != int or not 1 <= episode <= 25
                or type(value) not in (int, float) or not 0 <= value <= 100):
            raise ValueError("Invalid episode or progress")
        if row.get("split") in ("train", "guided"):
            development.add(episode)
            continue
        if row.get("split") != "eval":
            raise ValueError("Invalid split")
        start, evidence = row.get("start"), row.get("evidence")
        if (episode in eligible or type(start) not in (int, float) or start != 0
                or not isinstance(evidence, str) or not evidence.strip()):
            raise ValueError("Evaluation requires distinct episodes starting at zero with evidence")
        eligible[episode] = value
    overlap = development.intersection(eligible)
    if overlap:
        raise ValueError(f"Development/evaluation overlap: {sorted(overlap)}")
    if targets is not None:
        conflicts = development.intersection(targets)
        missing = set(targets) - eligible.keys() - conflicts
        extra = eligible.keys() - set(targets)
        if conflicts or missing or extra:
            raise ValueError(f"Target mismatch: development marked eval {sorted(conflicts)}, missing {sorted(missing)}, extra {sorted(extra)}")
    if not eligible:
        raise ValueError("No evaluation episode")
    return dict(episodes=eligible, mean_percent=mean(eligible.values()))


def audit_targets(directory):
    targets = set()
    for path in directory.glob("episode-*.split"):
        if path.read_text(encoding="utf-8-sig").strip() == "eval":
            targets.add(int(path.stem.removeprefix("episode-")))
    if not targets:
        raise ValueError("No evaluation split markers found")
    return targets


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("--audit", type=Path, help="Require all eval episodes in this live directory")
    args = parser.parse_args()
    try:
        targets = audit_targets(args.audit) if args.audit else None
        result = score(json.loads(args.records.read_text(encoding="utf-8-sig")), targets)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
