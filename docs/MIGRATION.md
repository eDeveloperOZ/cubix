# Swift migration checklist

Start with [the native build](DEVELOPMENT.md#native-development). Keep the
Python CLI, ctypes bridge and reference tests until the checks below are
green on a standalone installation. `CUBIX_LEGACY=1` forces the original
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
experiment directory. New training files carry additional metadata.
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

## Verification

- [x] Baseline, native executable and local image assembly.
- [x] Swift task, controller, sensor and reset checks. Compare native
  arrays to the original objective functions with tests/check_native_artifacts.py.
- [x] C ABI JointReach step and reset on one and four worlds.
- [x] Compare original Imitation, RL and RGB checkpoints with tests/check_policies.py.
- [x] Run editor training and live wrist replay, including a camera switch.
- [x] Decode 60 editor and 248 tabletop frames and check timestamps.
- [x] Compare 40 native IK plans against the reference at two release heights.
- [ ] Run the entire final native suite with `./tests/native.sh` after the
  two builds. Set SCENE and CUBIX_REFERENCE_PROJECT to exercise optional
  real-project checks. The script copies the latter and uses the shared
  GPU lock for hardware work. See [status](STATUS.md) for individual runs.
- [ ] Compare all remaining older weights and recorded outputs on both
  closed loops. Verify cancellation while fitting, repeated shutdown
  and failure of an external converter in the installed bundle.
- [ ] Test a clean installation outside the checkout and profile CPU
  scheduling, allocation and GPU idle time under the full UI.
- [ ] Remove the deprecated SwiftPM build engine workaround and
  AVAssetWriter adapter when the supported toolchain permits it.

The benchmark measures individual paths. It cannot establish generalization,
arbitrary scene support or a solved bowl-flip goal. Future tasks, ACT,
PPO, SAC and VLA remain outside this migration.
