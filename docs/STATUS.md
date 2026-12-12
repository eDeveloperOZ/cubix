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

## Next experiment

Replace the supplied lateral offset with a wrist image estimate. Compare against
known positions on a wider held-out set, including off-axis perturbations. Preserve
the scripted expert as a baseline. Expose task selection and trace inspection through
the same operations when adding the native UI. Current transfer is open loop after
the initial prediction. Camera-based learning and reinforcement learning remain future work.
