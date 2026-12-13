# Engineering handoff

Keep this file short. Replace the current result and next experiment when they change.
Git records the history. Include the date, hardware, command, acceptance criteria,
observed results and any unverified boundary.

## 2026-12-13 · Native preview

M1, macOS 27.2.1, Steel 0b8ca0e. See the [migration checklist](MIGRATION.md),
[build](DEVELOPMENT.md#native-development) and [measurements](PERFORMANCE.md).
Built the arm64 app, CLI and C ABI. hdiutil verified a local DMG. The original
viewer bridge rebuilt and 56 Python tests passed. RuntimeChecks passed the
custom hold controller, ordered pose near miss, BGRA padding and NumPy reset
examples. The Swift and Python image paths matched all 1728 features of
one recorded wrist frame. Imitation, RL and RGB matched six commands over
60 recorded steps each. Four-world CLI training and reload reached 4/4
on the same goals. The SDK passed one and four worlds including reset.

During migration the native Studio check passed the face pull (47.8 mm),
four-world imitation and RL, single-world replay (1/1 each) and task reload.
The two-object search correctly failed (0/1). Live RGB plus joints passed
1/1 on the demonstration layout with a different observer. Thirteen native
episode arrays matched reference scores. The tabletop camera localized 16
layouts with 0.129 mm mean error. The native single transfer passed and
Python Steel evaluation of the estimates passed 16/16. Track XY corrected
six times and passed. LeRobot exports aligned 60 and 248 decoded frames.
With the SciPy adapter the tray passed 7/8 training trials and both evaluation
layouts. The subsequent Swift planner matched 40 reference keyframe sets
within 7.01e-8 rad. This alone does not establish contact parity.

Final verification stopped before starting the standalone tray check.
Another Studio window held Steel's lock for the full 900-second timeout.
The final build includes the Swift IK planner, tutorial launcher and
corrected time-major imitation sampling. Its Swift checks and image build
passed. Do not attribute the earlier GPU results to those final changes.
After the other session releases the lock, run `./tests/native.sh` with a
saved scene and a copied v1 reference project, then compare the retrained
policies using `tests/compare_training.py`.

## 2026-12-13 · Authored poses and live RGB

Apple M1, pinned Steel 0b8ca0e. Run the three [authoring checks](STUDIO.md#integration-checks)
in fresh folders. The window check completed six goal changes including placement to
Joint reach. The second check authored an inverted bowl and cube on its base, checked
Start, restored both targets and a fixed camera, and correctly rejected an unsolved
trajectory (2 worlds × 2 rounds × 30 frames, 0/1 on replay).

A separate Joint reach experiment used 60 aligned SO-101 wrist frames from one successful
episode. Live RGB plus joints passed 1/1 on the same layout with a viewport switch in each
of two runs. Replacing the first image with the last at fixed joint inputs produced
maximum command changes of 0.05079 and 0.05204 rad over recorded states. This checks
image sensitivity. Generalization remains unverified. The existing editor check also
passed imitation and RL evaluation (1/1 each). 56 Python tests and Ruff passed.
The placement preset's RGB scoring reset has a synthetic regression test. The live
wrist success above is for Joint reach only.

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

## 2026-12-13 · Editor projects, visual sensing and feedback

M1, pinned Steel editor 0b8ca0e, macOS Command Line Tools. See the
[hardware checks](STUDIO.md#integration-checks). The editor started on a floor.
A top-face spring pull displaced a free cube by 47.8 mm. A saved SO-101 world
replicated four times. Scripted recording, imitation and four rounds of REINFORCE
ran on the same project. Both policies reached and held the target on one fresh
simulation each. The RL experiment learns one feedback gain. Reopening recovered
the task, both checkpoints and the recorded episode. Other world counts are unverified.

Across 16 test layouts the vision calibration gave 0.13 mm mean and 0.26 mm maximum
cube XY error. Predicted cube coordinates plus known bowl coordinates passed 16/16
physical transfers. Color and camera pose were fixed. All 248 decoded wrist timestamps
matched the action rows. A separate Track XY test used Steel state, dragging a cube from
(215, −55) to approximately (217, −48) mm during approach. After six updates the cube
lifted 54.3 mm, stayed gripped for 64 qualifying frames and settled in the bowl.

## 2026-12-13 · Editor placement

Apple M1, Python 3.12, pinned Steel 0b8ca0e. Follow the [Studio checks](STUDIO.md#integration-checks).
The bowl run trained without demonstrations, using four rounds of four simultaneous
worlds, seed 42 and ±8 mm per axis on both objects. The exploratory trials passed
2, 2, 2 and 3 of 4. The saved two-axis release correction was roughly (−5.6, +1.5) mm.
After project reopening the original layout and one separate reset both passed.
That reset placed the cube at (219.4, −47.0) and the bowl at (220.7, 78.2) mm.
The same two evaluation layouts passed with a tray after two rounds (7/8 exploratory
successes). The tray uses a 42 mm release height, the bowl 66 mm. The tray recording
contained 248 state/action pairs with object and destination XYZ at 30 Hz. The
separate reset was used during development to diagnose landing bias. These checks
verify a small end-to-end example and do not estimate generalization.

At 800 × 600, Build and Task had zero pixels with a channel difference above 10/255.
After a disk round trip 20 pixels crossed that threshold. The goal preview changed
231 pixels. These are regression checks for this scene and renderer. The separate
joint-reach check passed the face pull, episode, four-world imitation and RL,
single-world evaluation and reopen steps. The default Studio window launched and
closed automatically. 51 Python tests and Ruff passed.

## Next experiment

Finish the remaining [native checks](MIGRATION.md#verification) first.
Use disposable copies when comparing saved projects.


Test pose scoring against actual support and near misses, then collect a successful
manipulation demonstration. Compare RGB plus joints to joints alone with a held-out
layout and a shuffled-image control. Keep the scripted placement benchmark separate.
