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

[Studio](STUDIO.md) starts with the Steel editor and user-authored object poses.
Joint reach and calibrated placement remain explicit alternatives.
The tabletop demo and editor share the calibrated SO-101 geometry and grasp planner.
The table describes the broader design target. Keep the native UI and headless runs
on the same physics timestep, joint order, training code and success rule.

## Decisions

- Swift owns Studio, projects, simulation control and MLX jobs. Keep
  the runtime usable without AppKit. Python is the optional research
  client, reference workflow and specialty file converter. Maintain
  compatibility using recorded inputs and shared simulation checks.
  [Architecture](ARCHITECTURE.md) and [migration checklist](MIGRATION.md).


- Cubix is an independent package. Keep Steel Metal as the physics and rendering dependency.
  An upstream integration could move this package into Steel with the same module boundaries.
  Keep learning dependencies out of the solver. Maintain a single implementation.
- Use Metal for simulation and MLX on GPU for learning. Use shared buffers where practical.
  Keep I/O and control orchestration on the host. Neural Engine work is out of scope.
- Save a portable scene snapshot before learning. Keep the exact scene, joint order and
  measurable task tied to policies. A natural language instruction describes the task.
  Explicit metrics define success. Evaluate controllers on fresh instances of the same scene.
- Preserve Start when editing a goal. Bind targets and camera feeds to instance IDs.
  Keep the observer view independent of the sensor stream during recording and evaluation.
- Reuse existing tools through small adapters. Prefer portable scene folders and synchronized
  LeRobot data. Require explicit units, embodiment mapping and time alignment before training
  on an external episode.
- Developers should be able to add a task, controller, model, sensor or evaluator separately.
  Make assumptions testable with small fixtures and compare a learned policy to a simple baseline.

## Roadmap

These ten milestones describe the product. The five modes above describe
what a user does in one project. Track measured results in [STATUS](STATUS.md).
The SO-101 tabletop is a regression fixture. A new task, robot or sensor should
reuse the same editor, project and evaluation flow.

| Milestone | What a user should be able to verify |
| --- | --- |
| 1. Product Foundation | Create, save and reopen a project. Navigate all five modes without losing selection, scene history or models. |
| 2. Scene Editor | Build from an empty floor. Place robots and props by pointing or entering values. Inspect contacts and undo mistakes. |
| 3. Task Designer | Show a desired arrangement without changing Start. Set world or relative targets, tolerances, hold, optional order, rewards and reset ranges. Validate near misses. |
| 4. Sensors | Mount and inspect sensors in Build. Pick observation channels in Task. Record the same timestamped channels through the viewer and headless runtime. |
| 5. Demonstrations | Capture controller or manual episodes, review, trim, organize and export aligned data for LeRobot. |
| 6. Training Studio | Train locally with MLX, monitor replicated Steel worlds, cancel safely and reopen a versioned checkpoint. |
| 7. Evaluation | Run the same controller on original and edited starts. Compare success and reward against a baseline and inspect failed episodes. |
| 8. Generalization | Freeze splits before training. Compare camera, joints-only and image controls across unseen placements and appearance changes. Publish denominators and failures. |
| 9. Developer Ecosystem | Add an external model, controller, task, asset or sensor using documented interfaces and a small conformance test. |
| 10. Public Launch | Install a versioned release on a clean Mac and reproduce the guide and demonstration with the shipped example. |

**Developer preview → public beta.** Prove one repeatable path across
these milestones first. An independent user should be able to define a
goal, collect data, train, reopen, move a prop, run the saved policy and
explain the result. Keep a second, different scene as a check against
scenario-specific shortcuts. The first beta can describe working tools
while research continues. Claims about visual generalization require held-out
results. A manipulation demo needs actual grasp, lift and stable release
after changing the arrangement.

## Engineering priorities

1. Manipulation. Extend ordered world poses to relative poses, contact tests and
   multiple stages per object. Test a bowl flip followed by stacking against near misses.
   Benchmark the calibrated placement preset across reset ranges with separate evaluation seeds.
2. Sensors. Compare live single-camera imitation against joints alone on unseen layouts.
   Add synchronized views, depth, force and tactile observations, data export and
   randomized lighting and materials.
3. Learning. Extend the joint-feedback RL baseline to per-world resets and independent
   termination and truncation. Compare against imitation on held-out goals. Add ACT in MLX
   with action chunks and temporal ensembling, then evaluate a VLA with an explicit action head.
4. Interoperability. Explore LeRobot checkpoint conversion per architecture, beginning with
   an explicit input/output contract and numerical parity tests. Check each model license.
   Evaluate [MLX-VLM](https://github.com/Neywa-Labs/mlx-vlm) and other MLX components for visual
   encoders and language conditioning. Validate robot action heads separately.
5. Product. Keep the project browser, history and replay consistent across the five modes.
   Add further simulation backends when a shared task actually exercises their differences.

Use the scope of Isaac Sim and Isaac Lab as a reference for capabilities. Compare simulation
quality, throughput, memory and training cost on named hardware before making performance claims.
