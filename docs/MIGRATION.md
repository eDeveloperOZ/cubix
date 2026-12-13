# Swift migration checklist

Start with [the native build](DEVELOPMENT.md#native-development) and the
[product integration contract](RUNTIME.md). Keep the Python CLI, ctypes
bridge and reference tests for compatibility and comparisons. `CUBIX_LEGACY=1` forces the original
command launchers. The reference still uses temporary image and JSON files.

| Path | Native implementation | Compatibility boundary |
|---|---|---|
| Studio | AppKit lifecycle, menu, settings, Steel editor and five modes | Legacy flags use the original CLI |
| Simulation | Steel Metal single and batched sessions, Swift controls | Python make wraps JointReach only |
| Task | v1 identity, joint, ordered pose and placement scoring | Fixed horizons and shared batch resets |
| Sensing | Orbit, wrist, bookmarks, independent observer and RGBGrid | Synchronous host BGRA capture |
| Learning | MLX Swift feedback, RGB, REINFORCE, trajectory and placement search, XY and wrist calibration | Swift jobs in Studio, separate headless reach training |
| Episodes | Numeric safetensors and H.264 in Studio | Legacy NPZ import, LeRobot v3 export and Parquet via optional Python |
| Packaging | Local arm64 app and DMG scripts | Python during assembly, no distributor signing |

## Checkpoint contract

Keep scene and task hashes, name order and joint bounds together.
Project files use the original sorted v1 hash algorithm. A different
task selects a different experiment. Original files have no architecture
metadata except the RGB camera. The reader uses method, shapes and the
experiment directory. New Studio checkpoints include architecture, scene,
task, joint order, width, frame rate and seed. On load the editor rejects
conflicting identity fields if present. New RGB files also record the camera
and preprocessing contract. Scale and normalization tensors travel with
the weights.
Before overwriting training weights the project retains a history copy.
Use fresh run folders for tabletop training, which still replaces XY
and vision weights. Native Studio can read legacy successful demonstrations
via one-shot conversion into the session scratch area. Copy a project
before testing the old CLI on it.

- Imitation is a bias-free 1→16→1 tanh network on normalized error,
  with a 0.05 rad increment scale. RL uses a scalar gain and the same cap.
- RGB adds 1728 pooled color features and joint positions times four,
  with centering, scale floor 0.02, clipping to ±4, 64 hidden units,
  per-joint increment limits and demonstrated absolute bounds.
- Trajectory stores absolute commands [time,joints]. Placement stores
  [1,2] release correction in mm. The arm planner uses calibrated link
  transforms and projected damped least squares. NumPy-compatible seed
  and round select reset offsets. The original planner uses SciPy.
- XY uses separate 16-term pick/place fits. Wrist calibration uses the
  red centroid at reset and the known bowl position. The launch tutorial
  fits the original quadratic time series on four offsets.

## Python boundary

| Workflow | Requirements |
|---|---|
| Installed Studio and headless CLI | No Python runtime. Use native scenes, safetensors, H.264 and bundled Metal resources. |
| Reopen existing v1 scenes and evaluate their saved models | No Python. Preserve the entire UUID folder and its experiment hashes. |
| Retrain with NPZ-only demonstrations | Optional adapter requires Python, Cubix, NumPy and Python MLX. Convert once to a matching native file before offline retraining. Studio's automatic import uses session scratch. |
| LeRobot v3 and diagnostic NPZ export | The adapter reads safetensors with Python MLX. LeRobot additionally uses NumPy, pandas and PyArrow, plus PyAV for video. Tabletop export accepts a completed episode over stdin. |
| Python SDK | Python and NumPy plus the Swift dylib, task file and Steel resources. No Python MLX dependency for custom JointReach controllers. |
| Original CLI | Python and NumPy, Steel's Python bindings for simulation, MLX for learning, SciPy for reference IK, and the dataset extras as applicable. |
| Source build | Git, uv and CPython 3.12 for editor preparation, MJCF extraction, catalog and mesh verification. Shared setup provisions the reference environment including its optional packages. Native linking uses the pinned wheel's C++ runtime and metallib. |
| QA | pytest, Ruff and the reference environment. Numerical, recording and interoperability checks run outside the app. |

The installed app looks for an absolute executable in `CUBIX_PYTHON`.
The checkout build can also discover its sibling environment.
`CUBIX_NO_PYTHON=1` disables both. For an offline copy of a legacy
demonstration run the following in the development environment, targeting
a new file next to the NPZ in a **copy** of the experiment. Keep the same
stem and retain the source. The adapter only imports training fields.

```bash
"$LOCK" python -I -m cubix.adapter import "$source_npz" "$new_safetensors"
```

## Verification

- [x] Native app, menus and preferences, independent CLI, default SwiftPM
  engine, local DMG assembly and a private installation outside the checkout.
- [x] Build and Task exercise empty startup, SO-101, table, cube, bowl,
  tray, duplicate/delete, scene snapshots, independent previews, flip,
  surface picking, ordered targets, a physical pull and six UI goal changes.
- [x] Scripted and manual recording, fixed camera, orbit and wrist selection,
  H.264 and native tensors, optional LeRobot conversion and timestamp checks.
- [x] Four-world imitation and RL, image-conditioned cloning, trajectory
  search and placement training, evaluation, live camera switch and reload.
- [x] Swift-only planner on the bowl and tray. Compare resets, IK and
  rewards with `tests/check_planner.py`. Compare matching legacy experiment
  directories using `tests/check_replay.py NATIVE_DIR REFERENCE_DIR`. Use the
  same evaluation layout. The saved result contains only the last trial.
- [x] Reopen legacy copies, including an unsuccessful ordered trajectory.
  Compare RGB, joint, placement, XY, vision and tutorial checkpoints.
- [x] Cancel an active MLX fit in the window, check idle state and absence
  of partial weights, train again, evaluate and close. Test a converter
  that exits early. Check headless reset and stepping from Python.
- [x] Run [the isolated rebuild](DEVELOPMENT.md#isolated-build-and-hardware-acceptance)
  on the M1 with a fresh build home, interpreter and dependency caches.
  Check MLX binaries, 47 Steel shader sources, library load paths and
  deployment minima. Run the installed app with the temporary source,
  dependency and interpreter paths unavailable and no adapter.
- [ ] Repeat on an independent clean Apple silicon Mac. Run the installed
  hardware suite on macOS 14 before claiming support for that target.
- [x] Document the measured capture, grid storage and MLX synchronization
  boundaries, application memory and numerical tolerances.

## Remaining boundaries from the mission audit

- The local rebuild verifies functional reproducibility with the same
  OS, Apple SDK and driver. Resources and frameworks match across builds.
  Executables differ and contain build paths. No distribution signing,
  notarization or public release was performed.
- CubixRuntime is the public Swift package. The Steel and learning source
  groups are shared inside the built targets. The C and Python interfaces
  expose joint reach. Arbitrary Studio projects have no general headless
  trainer or independent per-world episode lifecycle.
- Preview creation, project persistence and small tabletop fits remain
  synchronous. Editor optimizer work runs off the main actor. Cancellation
  is cooperative and cannot interrupt an already submitted GPU operation.
  The H.264 writer still uses the AVFoundation pixel buffer adaptor for
  the macOS 14 target. Revisit it when raising that minimum.
- Steel capture is synchronous. File-free live inference still includes
  host transfers. GPU idle percentage, kernel traces and physical memory
  traffic require additional instrumentation. See [performance](PERFORMANCE.md).
- Success here measures the fixed regression tasks. The authored bowl
  flip and stack remain editable and scoreable but unsolved. ACT, PPO,
  SAC, VLA, new sensors and arbitrary model import remain future work.
