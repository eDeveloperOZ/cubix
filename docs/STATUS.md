# Engineering handoff

Keep this file short. Replace the current result and next experiment when they change.
Git records the history. Include the date, hardware, command, acceptance criteria,
observed results and any unverified boundary.

## 2026-12-13 · SO-101 joint reach

Apple M1, Python 3.12, MLX 0.32.5, Steel Metal based on upstream b667f07 with the local
editor changes. Follow [Development](DEVELOPMENT.md), then run
`./tests/smoke.sh "$SCENE"`. The original scene was a fixed SO-101 on a table with a cube.
A different scene may give different results.

32 demonstrations, seed 42. Evaluation on 32 new goals, seed 43, all six joints within
0.04 rad for the last six frames. MLX and scripted expert each passed 32/32, hold passed
0/32. MLX mean final absolute error was 0.000956 rad. The first goal matched all 60 frames
in Swift before and after reset. This measures joint reach only.
LeRobot v3 numeric import read all 206 PushT episodes (25,650 frames). No video or model import.

## 2026-12-13 · Cube transfer

On the same M1, run [the tabletop check](TABLETOP.md#reproduce). Four expert placements
and three held-out MLX predictions passed on two runs. The three test lifts measured
66.53, 62.32 and 66.61 mm at offsets 0, −4 and +4 mm. Bilateral holds lasted 67, 66 and
67 consecutive frames. Nominal Swift replay matched the six joint positions, cube and
bowl centres and bilateral contact flags for 248 steps and again after reset.
Check body names directly. The MJCF contains a joint and a body both named gripper.
A joint-first lookup can silently count the same moving jaw twice.

## 2026-12-13 · Studio and XY transfer

Apple M1 with standalone Command Line Tools and pinned Steel b667f07. Both
[launchers](../README.md#quick-start) opened from a clean checkout with a space in
its path. Follow [Studio](STUDIO.md#reproduce). The 25 scripts passed in simulation.
MLX passed 16/16 fixed tests and 32/32 seeded placements (42). The four initial
coordinates are provided, with no vision input or feedback after prediction.

The guided walkthrough at (201, −74) and (229, 94) mm lifted the cube 67.72 mm
for 67 qualifying frames, released over the bowl and settled. Across 248 samples
the saved Swift episode matched batch joint states and commands exactly. Maximum
XYZ difference was under 0.000001 m. Keep the same MLX reduction shape for single
and batch inference, and subtract positions in millimetres before converting to
metres. Tiny differences near finger contact can change release timing.

The four expert episodes round-tripped through numeric v3 export and import with
992 matching state/action pairs. Hugging Face Datasets also loaded both local
exports (992 expert rows and 248 Studio rows). The wrist view and walkthrough
are separate from the dataset. No upstream LeRobot training run or Hub upload has been tested.

## Next experiment

Record wrist frames aligned with each pre-action observation, validate episode
boundaries and timestamps in a video-aware reader, then compare image-based cube
localization with known XY on the same held-out layouts. Test disturbances separately
before claiming closed-loop correction. Keep a fixed script as the baseline.
