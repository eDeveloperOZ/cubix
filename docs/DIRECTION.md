# Product direction

Make it possible to move from a scene to an evaluated robot policy on one Apple silicon Mac.
A user should be able to repeat an experiment offline after setup, inspect failures and
replace any one component without rebuilding the rest of the workflow.

## Five modes, one experiment

| Mode | User action | Output shared with the next mode |
| --- | --- | --- |
| Build | Place a robot and objects in the Steel editor | Portable scene and named joints |
| Task | Choose observations, actions, reward, reset and success criteria | Versioned task with units and timing |
| Demonstrate | Record a script, operator or compatible dataset | Episodes with timestamps and provenance |
| Train | Select a model and seed, then train locally using MLX | Checkpoint and reproducible configuration |
| Evaluate | Compare against baselines and replay a failure | Per-episode metrics and a viewer trace |

[Studio](STUDIO.md) starts with the Steel editor and templates for joint reach and placement.
The tabletop demo and editor share the calibrated SO-101 geometry and grasp planner.
The table describes the broader design target. Keep the native UI and headless runs
on the same physics timestep, joint order, training code and success rule.

## Decisions

- Cubix is an independent package. Keep Steel Metal as the physics and rendering dependency.
  An upstream integration could move this package into Steel with the same module boundaries.
  Keep learning dependencies out of the solver. Maintain a single implementation.
- Use Metal for simulation and MLX on GPU for learning. Use shared buffers where practical.
  Keep I/O and control orchestration on the host. Neural Engine work is out of scope.
- Save a portable scene snapshot before learning. Keep the exact scene, joint order and
  measurable task tied to policies. A natural language instruction describes the task.
  Explicit metrics define success. Evaluate controllers on fresh instances of the same scene.
- Reuse existing tools through small adapters. Prefer portable scene folders and synchronized
  LeRobot data. Require explicit units, embodiment mapping and time alignment before training
  on an external episode.
- Developers should be able to add a task, controller, model, sensor or evaluator separately.
  Make assumptions testable with small fixtures and compare a learned policy to a simple baseline.

## Roadmap in dependency order

1. Manipulation. The first editor goal binds the arm, object and destination by ID.
   Keep the goal relative to the destination and independent of color. Separate reset
   ranges from the immutable start and keep a dedicated evaluation stream. Next,
   benchmark placement against the uncorrected script across layouts and containers,
   then extend the grasp planner to rotated instances and additional geometries.
2. Sensors. Move from one calibrated wrist observation to continuous visual tracking. Add depth,
   force and tactile observations, data export and randomized lighting and materials.
3. Learning. Extend the joint-feedback RL baseline to per-world resets and independent
   termination and truncation. Compare against imitation on held-out goals. Add ACT in MLX
   with action chunks and temporal ensembling, then evaluate a VLA with an explicit action head.
4. Interoperability. Explore LeRobot checkpoint conversion per architecture, beginning with
   an explicit input/output contract and numerical parity tests. Check each model license.
   Evaluate [MLX-VLM](https://github.com/Neywa-Labs/mlx-vlm) and other MLX components for visual
   encoders and language conditioning. Validate robot action heads separately.
5. Product. Extend the five Studio modes with a project browser, experiment history and replay.
   Add further simulation backends when a shared task actually exercises their differences.

Use the scope of Isaac Sim and Isaac Lab as a reference for capabilities. Compare simulation
quality, throughput, memory and training cost on named hardware before making performance claims.
