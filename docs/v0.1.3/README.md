# Team Orin · Tricky Doors v0.1.3

[PowerPoint presentation](Orin_013.pptx) · [Slide PDF](Orin_013.pdf) · [Technical report](Report_013.pdf) · [English and Turkish speaker notes](notes.md)

The PowerPoint file contains 38 English slides with bilingual notes for five speakers. The same notes link to the underlying screenshots so presenters can inspect the full images. The PDF version shows slides only.

## Episode progress

**Locked Apartment advanced by 55 percentage points.** The AI assistant handled room exploration, inventory and gestures. The local apartment policy solved the queens board and selected the successful chip moves. The session stopped at the microwave keypad. No episode was completed during this run.

| Episode | Start | End | Gain |
|---|---:|---:|---:|
| 1 · Locked Apartment | 0% | 55% | +55 pp |
| 2 · Amusement Park | 6% | 6% | 0 pp |
| 3 · Secluded Island | 0% | 0% | 0 pp |
| 4 · Magic World | 0% | 0% | 0 pp |
| 5 · Floating Islands | 100% | 100% | 0 pp |
| 6 · Museum | 0% | 0% | 0 pp |
| 7 · Hospital | 0% | 0% | 0 pp |
| 8 · Theater | 0% | 0% | 0 pp |

Only Episode 1 was attempted. The other seven rows record the first selector page for context. [Initial screen](start.jpg) · [Progress data](progress.csv) · [Last puzzle screen](frames/1306.jpg)

![Final episode selection](progress.png)

## Evidence and reproducibility

| File | What it measures |
|---|---|
| [clicks.csv](clicks.csv) | Eight queen clicks and eleven successful chip swaps in 640 × 360 coordinates. Two ineffective attempts at (135, 155) occurred between frames 591 and 595. |
| [replay.csv](replay.csv) | Independent decisions on eleven chip frames. The explorer reduced the distance four times and the graph policy did so eleven times. |
| [crossed.csv](crossed.csv) | Four policies on the 360 reachable starts for the live rail layout. |
| [chips.csv](chips.csv) | The same policies on the other layout with 720 reachable starts. |
| [frames](frames/) | Original gameplay captures, including the decision inputs and visible rewards. |

Run from the repository root after installing the dependencies. These commands use the local Python environment and do not send input to the game.

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:TRICKY_VLM = "0"
$env:TRICKY_NO_PERSIST = "1"
& $py -m evaluation.apartment_replay docs/v0.1.3
& $py -m evaluation.compare_chips regular-check.csv
& $py -m evaluation.compare_chips crossed-check.csv --crossed
& $py -m unittest discover -s tests -t .
```

The rail detector was calibrated during play. Replay evaluates the resulting policy on the same development path. The symbolic benchmark assumes exact state information. Neither measurement estimates autonomous completion across new episodes.

## Performance evidence

[Workbook](performance/metrics.xlsx) · [Summary](performance/summary.csv) · [Puzzle intervals](performance/puzzles.csv) · [BFS layers](performance/layers.svg) · [Input trace](assisted_trace.csv)

Slides 15, 21, 23, 35 and 36 and report pages 9–10 cover the search and interaction measurements. The assisted run recorded 854 taps and 55 drags in 3,576.249 seconds, including pauses. Its 55 percentage points of progress do not establish autonomous completion. Frame intervals exclude their first action and include their last action. Frame zero is the initial record.

Run `python -m evaluation.historical` from the repository root to regenerate the tables and charts under `data/metrics/historical/`. The inputs are the relative action trace, progress.csv, crossed.csv, chips.csv and the two reconstructed boards in evaluation/historical.py. The solver counts are offline measurements. No historical API latency or CPU usage was inferred.
