# BLG521E experiment protocol

The December pilot used Steam at 1600 × 900. No gameplay guides or cloud calls were used in the new trials. The old agent logs include a Gemini-based controller and local fallbacks. Its name alone cannot identify a specific API response.

## Offline comparisons

Run from the project root in PowerShell.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m unittest tests.test_experiments tests.test_course_demo tests.test_apartment
& $py -m evaluation.compare_chips chips.csv
& $py -m evaluation.policy_replay data/live/805b785bbeb14a93997e5038ff121f7c.jsonl
& $py -m bridge.chip_demo data/live/805b785bbeb14a93997e5038ff121f7c.jsonl --show 0
```

The CSV has four rows per start. Random uses seed 521 concatenated with the initial board. Greedy counts mismatches including the empty slot and breaks ties in adjacency order. Memory prioritizes unvisited successors before mismatch count. Reverse BFS uses the true distance to goal. All have 34 moves. The solved starting position counts. Recorded replay needs the local training JSONL and frames, excluded by Git. Each policy receives an independent frame without prior actions. A legal proposal must hit a neighboring chip within 22 logical pixels on the 640 × 360 board. The closer flag tests a decrease in shortest distance.

## New Steam experiments

Open the intended episode and check its number before launching. Use a new output directory. The CLI trusts the operator's episode label. Preview omits mouse input. Add --apply to play.

```powershell
$env:TRICKY_VLM="0"
$env:TRICKY_NO_PERSIST="1"
& $py main.py live --episode 5 --split probe --steps 16 --burst 3 --frames --out data/live/experiment --policy experiments.local_hybrid:decide
```

For development only, insert --policy experiments.case_memory:decide before the local policy. It reads earlier agent observations in data/live and rejects training or evaluation splits and episodes above 9. It uses up to 350 qualifying transitions. Changing the archive can change its output. Set TRICKY_CASE_DIR to select a fixed archive. Do not mix retrieval runs into held-out scores.

The original pilot used 36 decisions in episode 1 before the controller revision. Episodes 2–9 were development probes. Episodes 10–15 used isolated eval sessions, a fresh exploration graph and 16 decisions apiece. The batch driver used a 0.55 second post-action delay and three capture samples. The normal CLI delay is 0.7 seconds. Animations and game timing can change the trajectory. Inspect the following observation's previous.action to distinguish proposed taps from executed taps. The changed count uses a 0.015 frame-change threshold. A scene transition can increase this count without increasing game progress.

No automatic reset is part of the CLI. Keep the save backup private. Return to the selection menu to read the percentage after each run.

## Visual trajectory reuse on a known episode

The Floating Islands experiment used 932 earlier observation/tap pairs, compressed to a 98-tap plan. Dynamic programming removes loops with near-identical scenes and inventory strips. This is instance-based imitation on a development episode. It cannot demonstrate generalization. During this run the controller stopped twice for changes (overlay recovery, then bounded realignment). The three segments used 32, 31 and 27 taps. The selector showed 11%, versus 13% on the old save. The third segment ended when visual matching failed. No puzzle walkthrough was used.

Extract floating5.npz from Floating_Islands.zip into data/live. Alternatively train with the command below, using a new filename. The archive changes between runs. For repeatability use the packaged model. Start from the opening view of episode 5. The preview command omits --apply. The CLI uses the final controller, so it will not reproduce all three intermediate versions.

```powershell
& $py -m experiments.trajectory 5 data/live/new5.npz --limit 950
$env:TRICKY_PATH_MODEL="data/live/floating5.npz"
& $py main.py live --episode 5 --split probe --steps 98 --burst 12 --frames --policy experiments.trajectory:decide
```
