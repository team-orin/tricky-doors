"""Reproduce the assisted run aggregates and deterministic solver counts without Steam."""
import argparse
import csv
from collections import Counter
from pathlib import Path
from statistics import mean

from evaluation.metric_export import export
from evaluation.metrics import measure
from solvers.chips import CROSSED, chip_plan, _distances
from solvers.queens import solve


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def build(source, output):
    rows = read(source/"assisted_trace.csv")
    if any(int(r["frame"]) != i for i,r in enumerate(rows)):
        raise ValueError("Non-contiguous assisted trace")

    def interval(label, start, end):
        actions = Counter(row["op"] for row in rows[start+1:end+1])
        elapsed = float(rows[end]["elapsed_s"])-float(rows[start]["elapsed_s"])
        return dict(puzzle=label, first=start, last=end, seconds=round(elapsed,3),
                    taps=actions["tap"], drags=actions["drag"])

    total = interval("Assisted",1,1306)
    summary = dict(scope="Episode 1, AI-assisted play including pauses",
                   trace_frames=len(rows), elapsed_s=total["seconds"],
                   taps=total["taps"], drags=total["drags"])
    count = total["taps"] + total["drags"]
    summary.update(inputs=count, inputs_per_min=round(60*count/total["seconds"],3))
    progress = read(source/"progress.csv")[0]
    gain = int(progress["end_percent"])-int(progress["start_percent"])
    summary.update(progress_points=gain, inputs_per_point=round(count/gain,3) if gain else None)
    puzzles = [interval("Queens",531,539), interval("Chips",589,604), interval("Lock",680,749)]
    benchmark = []
    for filename in ["crossed.csv","chips.csv"]:
        data = read(source/filename)
        for name in ("random","greedy","memory","bfs"):
            trials = [row for row in data if row["method"] == name]
            solved = sum(int(t["solved"]) for t in trials)
            benchmark.append(dict(layout=filename, method=name, trials=len(trials), solved=solved,
                                  success_pct=round(100*solved/len(trials),3),
                                  mean_moves=mean(int(t["moves"]) for t in trials),
                                  mean_revisits=mean(int(t["revisits"]) for t in trials)))
    output.mkdir(parents=True, exist_ok=True)
    with measure("recompute", persist=False) as run:
        _distances.cache_clear()
        chip_plan(".OGBPY", edges=CROSSED)
        solve({1:4,7:7}, {(2,6),(1,4),(3,8),(4,3),(8,5),(7,7),(7,2),(5,7)})

    def counts(key):
        return [{k:v for k,v in item.items() if k not in ("elapsed_s","elapsed_ms","step")}
                for item in run.tables[key]]
    tables = dict(Summary=[dict(metric=k,value=v) for k,v in summary.items()],
                  Puzzles=puzzles, Layers=counts("Layers"), Queens=counts("Queens"),
                  Benchmark=benchmark[:4], Regular=benchmark[4:],
                  Actions=[dict(operation=k,count=total[k]) for k in ("taps","drags")])
    export(output,tables)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path("docs/v0.1.3"))
    parser.add_argument("--output",type=Path,default=Path("data/metrics/historical"))
    args = parser.parse_args()
    build(args.source,args.output)
