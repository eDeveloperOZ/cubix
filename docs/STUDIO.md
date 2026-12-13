# Cubix Studio

## Local integrated review

Open **Cubix Studio Review.command** in the product checkout. It starts
the frozen native app in `.build/Cubix Studio Review.app` and uses
`runs/studio-review` for the project list, examples and scene exports.
Quit other Cubix sessions before starting. Studio holds the shared Steel
GPU lock while open. The earlier Preview 01 remains separate.

1. Open **Wrist** from Recent projects. In **Demonstrate** select the
   recording from scene v1 and choose **Watch recording**. The saved
   wrist video plays independently of the simulation, even with a blank
   goal on v2. The picker covers all saved scene versions and tasks.
   Joint-only episodes still show details. A missing video is reported.
2. In **Evaluate** choose **Replay original** and **Play policy**.
   Then choose **Test current layout** and **Play policy**. Compare both
   scores. Changing View leaves the RGB input on the recorded sensor.
   Select **Current project** to return. Repeat with **Placement** to see
   how a planned path changes with the starting positions.
3. For a fresh test create a new SO-101 template. Choose **Joint reach**
   in Task and select the wrist RGB sensor. Use **Script** and **Record
   episode** in Demonstrate. After a successful recording choose **Train
   RGB policy** in Train, then RGB in Evaluate and play.

The footer describes actual saved collision geometry. Stock arm and bowl
assets have 20 shapes and 3.8 mm walls in this build, versus 4 shapes
and 3.4 mm on the older template. Opening an old scene retains its
original assets. Tests across layouts reject different contact geometry.
Native recordings and NPZ exports with the same base name share one entry.
NPZ-only details require the optional local Python adapter. Saved MP4s can
also be read from the existing single-episode LeRobot export folder.

## Native workspace

Build Studio with `./scripts/build-app.sh`. In an isolated product checkout
use `CUBIX_CACHE="$PWD/.build/product" ./scripts/build-app.sh` and then
`"./Cubix Product.command"` from the repository root. This launcher uses
the local Swift binary and holds the shared Steel GPU lock for the lifetime
of the window. Close Studio before running another Metal test. On first
launch use **Skip**, Escape or Space to go straight to the editor. Reduce
Motion suppresses both the introduction and the shorter loading animation.

- Start with the empty floor or choose **SO-101 template**. Use **+** in
  the hierarchy to add objects or robots. Select an item, edit its position
  in the units shown, and apply changes before switching modes. The optional
  **Tabletop demo** keeps its separate controller and example data.
- Use ⌘1 through ⌘5 for Build, Task, Demonstrate, Train and Evaluate.
  Drag the panel dividers or toggle the panels with ⌘0 and ⌥⌘0.
  In Build press Space for physics, then Space to pause, → to step,
  R to reset, C to reset the camera and **Stop** to return to editing.
- Use ⌘N for a new project, ⌘S to save, ⇧⌘S to save a separate folder,
  and ⌘O to open a folder. The project menu lists recent projects.
  Entering Task saves the scene. An unnamed project gets its own folder
  under `runs/studio/Workspaces`. A moved app uses the same layout under
  `~/Library/Application Support/Cubix`. Settings sets the next launch's
  default world count.
- To move a project, copy its entire folder including `Workspace.json`
  and `Scenes`. Opening a standalone Steel editor scene or an older UUID
  project creates a separate copy. **Export Steel Scene** exports editable
  geometry only. Use **Save Project As** to include the experiments.
- Try **Task → Joint reach**, record a scripted episode in Demonstrate,
  train with behavior cloning, then open Evaluate. Change the instruction
  in Task and return to Evaluate. The previous model stays in the left
  panel under its original scene version, task ID and instruction.
  Select it to review and run it read-only. **Current project** returns
  to the working version. **Create working copy** opens a separate project
  based on that experiment. The model list also includes archived weights
  from earlier training on the same task.

New native demonstrations are safetensors with an optional adjacent
H.264 movie. MLX Swift reads the raw pooled RGB features from the
tensors. If the checkout converter is available, Studio also writes the
LeRobot and NPZ demonstration. A standalone app retains the native files
without exporting. Set `CUBIX_NO_PYTHON=1` to disable conversion or
`CUBIX_PYTHON` to the absolute interpreter in an environment with Cubix
installed. Enable `CUBIX_EXPORT_NPZ=1` to convert extra diagnostic arrays.
The placement preset uses a native calibrated arm planner and a NumPy-compatible
reset stream. SciPy references below describe the original workflow.
Native training writes the same policy filenames and preserves the
previous native training checkpoint in an experiment history folder.
Evaluation logs represent the latest trial. During an editor training job,
use **Stop** and wait for the job to stop
before switching modes. Cancellation is checked during optimizer updates.
A converter already processing a finished episode may finish separately.
The tabletop example still replaces its XY and wrist weights on retraining.

[Migration coverage](MIGRATION.md) · [Native hardware checks](../tests/native.sh)

## Test a saved controller after moving a prop

1. Move a free object in Build, keeping its support, size, robot and other
   assets unchanged. Open **Evaluate** even if the new goal is still empty.
2. Under **Saved experiments**, choose **Test current layout** for an
   earlier revision, then play. This overlays the current movable object poses
   on a temporary copy of the original experiment. The task, robot, assets
   and sensors come from that experiment. Object targets stay in world space.
3. Choose **Replay original** on the same entry and play again. Compare the
   two fixed starts by success and reward. The comparison excludes sampled
   layouts and clears when you switch checkpoints or return to **Current project**.
   Use **Create working copy** from the original to edit a separate project.

A trajectory replays fixed commands. An RGB policy can react to a changed
image. A successful training round alone cannot predict either replay.

## Build and Task authoring

### Cameras and observations

1. In Build, use **View → Orbit** to frame the scene, then choose
   **Cameras → Add camera** in the left panel. Select a fixed camera to
   edit its name, world position and aim point in millimetres, and vertical
   field of view in degrees. Apply the edit and save the project. Move away
   from the lens in Orbit to see the 16:9 view cone. Use **Look through
   camera** to inspect its image. The SO-101 wrist camera follows the arm
   during editing and uses displayed simulation poses during playback.
2. In Task select **Observations → RGB**. Joints are always observed. Add
   one camera or leave RGB off. **Default scene** uses the canonical frame.
   To reproduce a custom angle, add a fixed camera in Build. The sensor is
   saved with the task. A change of sensor creates another task identity.
3. In Demonstrate check the observation label before recording. Changing
   **View** changes the viewer independently of the recorded camera. Under
   Train, **Train RGB policy** uses the same input and successful recordings
   for that task. Changing the calibration of a fixed camera gives it a
   fresh ID. A task that still refers to the earlier calibration marks it
   as previous. Select the new camera in Task when ready to collect new data.
   A rename alone keeps the original ID. Older tasks without the optional
   observation field retain their identity and existing model checks.

### Edit the desired state

- Choose **Task → Scene goal**. **Start** shows the saved layout.
  In **Goal**, click a movable object and then a surface to place it.
  Click the selection again or use Escape to cancel. The hierarchy also
  selects objects. Use the axis buttons to translate or rotate in increments.
  **Exact transform** accepts world X/Y at the placement pivot, Z at the
  lowest collision point, and rotations in degrees. Press Return or Apply.
  A rotation preserves that bottom height. Change Z explicitly to lift an
  object. Revert discards pending input.
- Build and Goal share the prop controls. The template cube starts at
  (215, −46, 300) mm. Entering 180 in X moves the pivot 35 mm in the
  negative world X direction. The 30 mm cube center is at Z = 315 mm.
  Changing Goal leaves the original cube at X = 215 mm.
- Moving or rotating an object adds a target. Select the bowl, enter
  180° on X, apply, then select the cube and click the exposed base.
  Use the target list to remove targets or reorder their final arrivals.
  A tie counts. The position tolerance is in millimetres. Rotation can be
  unrestricted or constrained in degrees. All targets must hold together
  for the final interval, measured in frames. Use **Joint reach** or the
  optional **Pick & place example** for the earlier controllers.

### Limits

Placement checks compare the actual table panels, boxes, tray panels,
bowl walls and base in their oriented poses. The bowl's cylindrical base
uses a 64-sided outer prism with less than 0.042 mm radial excess.
Separation checks allow 0.01 mm of numerical noise. Click placement takes
the upper collision surface at the clicked world X/Y. A rejected edit
keeps the last accepted transform. These are static checks for supported
single-body props. They exclude the robot links, arbitrary mesh colliders,
motion paths and stability under gravity. A valid pose does not establish
that a controller can learn the manipulation.

## Original workflow (Python reference)

Start with `CUBIX_LEGACY=1 "./Cubix Studio.command"` in the checkout. The default window is a Steel scene
editor. **Tabletop demo** opens a separate calibrated pick-and-place example. Switching
back preserves the editor document.

## Build a project

**Build** starts with a floor. Add a table, cube, bowl, tray or robot, or import MJCF. Select an object
and click a surface to place it. In **Play**, left-drag a movable body by a visible face.
Steel applies a spring at the hit point. Scroll while holding to move the pull plane in
depth. Release to let go. **Return to Edit** restores the authored layout. Use **Save As**
to keep an editable folder. Select a prop and press **Duplicate** (⌘D) to create a
separate instance. Check its location before pressing Play.

**Open → Scene library** (⌘O) and **Save As** start at
`~/Library/Application Support/Cubix/Scenes`. Set `CUBIX_SCENES` to an absolute path to
use a shared folder across checkouts. Choose **Browse** for existing Steel scenes or
**Training projects** for the current run's snapshots. Select the folder containing
`editor.json`, `scene.json` and `scene.bin`. Save As creates a new scene folder.
Open the project snapshot to recover its task and weights. A separately saved copy of
the geometry does not include training history.

## Define a goal in the scene

In **Build**, add a table, SO-101, bowl and cube. **Task → Scene goal** starts with no
targets for a fresh scene with movable props. **Preview → Goal** shows a separate
copy. It matches **Start** until you apply a target. A saved project restores its
previous goal type. Select **Scene goal** to leave a preset.

1. Under **Edit object**, choose the bowl, click **Flip 180°** and **Add target**.
   This keeps the lowest point at the same height. You can also type a position
   in millimetres and rotation in degrees. **Use start pose** resets the draft.
2. Select the cube. Turn off **Match rotation** if any orientation is acceptable.
   Choose **Place on surface…** and click the exposed base of the inverted bowl.
   The click applies the target. Use **Apply target** to commit further edits.
3. Adjust each tolerance, the duration and final hold, then **Save task**. Targets
   refer to individual free, single-body objects by ID. Each gets one world pose.
   The last entries into tolerance must follow list order (ties allowed). All
   targets must stay satisfied together for the final hold. Remove and re-add a
   target to move it to the end. Unlisted objects have no pose constraint.
4. **Train → Train on Metal** samples smooth joint trajectories and scores the
   simulated results. A successful manual demonstration can seed the search.
   Native Train shows successes in the last saved round. For each object it
   counts worlds reaching 1 mm displacement from their own reset at any step
   and shows the peak across worlds. A change in angular error of at least 1°
   is a separate signal. Rotations that preserve that error can go undetected.
   **Trajectory** saves the highest reward across rounds even if every attempt
   failed. Replay the fixed commands in Evaluate to check the result. An RGB
   policy instead uses fresh camera and joint observations at each step.

The score checks poses. It cannot prove contact, a particular grasp or support
by another object. Moving the bowl after authoring requires updating the cube
target too. A goal preview only illustrates your request. The short regression
run does **not** solve the flip and stack task.

## Record and use a camera

**View** switches between **Orbit** and mounted SO-101 wrist cameras. From Orbit
in an idle single-world Task, Demonstrate or Evaluate view, frame the scene and
press **Add camera**. Fixed views persist in the project's `cameras/views.json`.
The free Orbit feed records the default scene framing. Pin a camera to reproduce
a custom angle. Train keeps the parallel overview and has a separate **Input** picker.

1. For a quick test select **Task → Joint reach** with the default angles and use
   the reference controller. For a scene goal, use manual joint controls.
2. In **Demonstrate**, select a view, enable **Record RGB from selected view**
   and complete a successful episode. The camera is locked at recording start.
3. In **Train**, choose the matching **Input** and press **Train RGB policy**.
   MLX fits joint command increments from pooled RGB and current joint angles
   using successful recordings for this task and camera. Retraining replaces
   the task's single `RGB.safetensors` checkpoint.
4. **Evaluate → RGB → Play policy** reads a fresh image before each command.
   Change **View** to watch from another angle. The policy keeps its training
   camera. Only one camera drives each model. Test new layouts separately.

## Place a cube inside a container (optional preset)

1. In Build, use **Add Object → Table**, **Add Robot → SO-101**, then add **Cube**
   and **Bowl** or **Tray**. Use one fixed arm and an unrotated, free 30 mm cube.
   Keep them and the upright container on the same level surface. New SO-101 instances
   use the demo's wrist mount and simplified contact pads. For older Steel scenes
   with the stock arm, replace the arm from the Cubix catalog to enable this task.
2. **Task → Pick & place example** selects the object and destination by instance ID. The
   instruction is a label. **Goal** shows the cube centered inside the selected
   container in a separate preview. **Start** returns to the authored layout.
   The goal follows the chosen container even when its position varies.
3. Each X/Y control sets a uniform half-range in millimetres around one authored
   coordinate. Zero locks that axis. Defaults are ±8 mm on both objects. A seed
   reproduces the sequence across runs. Change it to get a new sequence. The reset
   areas must fit the table and stay clear of other props. These checks do not
   guarantee arm reach or a collision-free path. Start near X 215 mm, cube Y −46 mm
   and container Y 75 mm relative to the base. **Save task** keeps the settings.
4. **Save task and train** opens Train. Choose parallel worlds and rounds, then
   press **Train on Metal**. Each world gets a fresh layout each round. The planner
   uses object poses from Steel's editor, independent of color. SciPy solves the
   arm geometry on the host. MLX samples a two-axis release correction and updates its
   mean from the better half of the trials and their landing errors. This trains
   a correction to a scripted grasp. It does not learn the entire motion from scratch.
5. In **Evaluate**, choose **Placement** and press **Play policy**. Use the held-out
   switch for a reproducible sample from a separate random stream. A locked axis
   stays fixed. The plan runs once from reset, without visual tracking.
   **Demonstrate** can also record the script or manual commands independently.

**Success** requires both jaws on the cube more than 20 mm above its start. During
the final 15 frames at 30 Hz the cube must touch only the chosen upright container.
Its center must stay within 12 mm horizontally and 20 ±3 mm vertically from the
container origin. Both objects must move less than 2 mm per axis in that interval.
Each rollout lasts 248 frames. The project experiment folder stores per-round
`placement-round-*.npz` measurements, `Placement.safetensors` and the latest
`Placement-evaluation.npz`. A successful example does not imply arbitrary layouts work.

## Joint reach

**Task** snapshots the current document into `runs/studio/projects/<id>/` for training. Start with
the SO-101. Joint reach uses angular joints with bounded position actuators. Use a fixed
base for the first test. An empty scene or passive model can be simulated in Build but
needs an actuated robot to train. The instruction labels the dataset. Set the actual goal
using the angle sliders, tolerance, episode length and final hold duration. Success requires
all joints within tolerance throughout that final interval. The separation of observations,
actions, rewards and episode rules follows the
[Isaac Lab task design](https://isaac-sim.github.io/IsaacLab/main/source/how-to/create_manager_rl_env.html).

**Demonstrate** records a fixed-length episode of the reference controller or your manual
joint targets. Enable **Record RGB from selected view** to include video. Use a longer horizon
for manual input. At completion the run saves numeric arrays for learning and a local
LeRobot v3 folder with the instruction, joint angles, goals and commands. Failed episodes
are retained for inspection. Stopping early discards the partial episode.

**Train** replicates the frozen scene in one Steel Metal session. Select 2, 4, 8 or 16
worlds, subject to device memory. Each step reads joint state and sends position targets.

- Behavior cloning fits a shared MLX feedback network from a live scripted batch plus
  completed successful recordings. Goals in the batch vary in distance from the start.
- RL samples a proportional gain per world and updates a Gaussian policy mean with
  REINFORCE on MLX. Reward is negative mean absolute angular error plus one for success.
  The exported controller uses the learned mean. This is a one-parameter baseline.

**Evaluate** loads a checkpoint for the active scene and task into a fresh simulation.
Use **Projects in Finder** to locate the folder. Reopen that folder in Build and select
Task to resume. A changed scene or task gets separate outputs. Retraining the same
method on the same task replaces its current weights. Training and replay are simulated.
Wall-clock speed depends on the hardware and scene.

## Tabletop demo

- **Train** fits separate cubic surfaces for pick and placement from 25 paired
  [scripts](../examples/tabletop/grid.json). Each object spans a 5 × 5 grid.
  Re-training replaces `runs/studio/xy.safetensors`. Training uses the supplied
  keyframes. Saving a recording does not automatically add it to training.
- **Build** changes world coordinates in millimetres. Release each slider to
  reset the preview. Both X ranges are 190–238. Cube Y is −85 to −25 and bowl Y
  is 65–105. These are calibrated areas of a single tabletop.
- **Task** displays the thresholds. **Demonstrate** loads the original layout and
  commands of a script. Switch controllers in the bottom bar to keep your edited
  layout. A fixed script can miss after moving an object.
- **Play** starts from reset. Switch cameras without restarting. **Evaluate**
  reports the longest continuous bilateral lift, release and final settlement.
  The Swift probe checks contacts at the end of a frame. The Python batch reads
  contacts from the last solver substep. The two checks can differ at transitions.
  A completed run updates `runs/studio/latest.json`. Save it before resetting.

### Controllers

**Vision** fits a quadratic pixel-to-table mapping on MLX using the centroid of the red
cube in 25 initial wrist renders. It predicts cube XY once and takes bowl XY from the
scene. This calibration assumes the same lighting, camera, object color and starting
pose. **Track XY** takes world positions from Steel every three frames. It updates the
pick until frame 75 and the destination until frame 154, blending new commands over six
frames. Try pulling the cube a few millimetres just after Play. Beyond the calibrated
bounds the controller retains its last plan. Neither controller trains on arbitrary video.

## Files on your Mac

The launchers use `~/.cache/cubix` for verified meshes and a pinned Steel checkout
with its builds. Set an absolute `CUBIX_CACHE` to override the default, or use
`XDG_CACHE_HOME` to change the parent. Until the editor is available upstream, the launcher pins the
[Steel editor and joint controls fork](https://github.com/eDeveloperOZ/steel-metal/commit/0b8ca0ed1701fe8fa2762837487976920c57d829).
The bridge compiles the editor with the matching Viewer modules. It applies checked
Cubix changes to build-local copies in `.build/Editor`, leaving Steel's checkout intact. Custom
`STEEL_METAL_PATH` checkouts must include SteelViewerEditor and RobotJointControls.
Additional catalog robots use Steel's own cache.
The checkout-local `.venv`, `.build` and ignored mesh links are regenerated as needed.
Deleting the cache requires a new download and build. Keep your work in `runs/`
or another durable directory. Local outputs are ignored by Git.

## Tabletop recordings

Enable **Record RGB** before Play for wrist video. Use **Save LeRobot v3 episode** in Evaluate, then **Show dataset in Finder**.
Each save gets a new folder under `runs/studio/datasets/`. To export all four
expert episodes from the wrist example, run the following in Bash after the demo.

```bash
source scripts/setup.sh
cubix export-lerobot --output runs/tabletop-dataset
cubix import-lerobot runs/tabletop-dataset --episode 0 --output runs/first.npz
```

Use new output paths. Each [LeRobotDataset v3.0](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)
folder contains a dataset card, a shared Parquet data shard, tasks, episode ranges,
feature definitions and statistics. Each 30 Hz row pairs six pre-step angles with
six absolute targets in radians. Environment state stores cube and bowl XYZ in metres.
The final row marks termination and success. Studio adds `meta/cubix.json` for the
controller, placement and score. Optional RGB is stored as H.264 video
at 640 × 360, encoded with VideoToolbox. One image is sampled before each command.
The exporter decodes the file and checks presentation timestamps before publishing
the folder locally. Allow space for temporary uncompressed frames. Wrist PNG inspection
samples and Studio movies are separate. Before sharing, check
licenses, review failures and verify with the intended downstream loader. No uploads
or external accounts are involved.

## Reproduce

From the checkout root in Bash, set up the CLI and run the fixed layouts before
the seeded test. The second command pair uses a separate directory to retain both
reports and the corresponding arrays.

```bash
source scripts/setup.sh
"$STEEL_METAL_PATH/Tools/gpu_lock.sh" cubix train-xy
"$STEEL_METAL_PATH/Tools/gpu_lock.sh" cubix evaluate-xy
"$STEEL_METAL_PATH/Tools/gpu_lock.sh" cubix train-xy --run runs/random
"$STEEL_METAL_PATH/Tools/gpu_lock.sh" cubix evaluate-xy --random-seed 42 --run runs/random
```

Inspect `xy-results.json` and `xy.npz`. The [fixed set](../examples/tabletop/validation.json)
has 12 off-grid layouts and four new pairings of grid corners. The seeded command
draws 32 integer layouts. To regenerate the IK grid, install SciPy 1.14+ separately
and run `python examples/tabletop/generate_grid.py`.

### Render a guided walkthrough

This automates the Studio controls, trains a fresh model, steps the live physics
session and saves a numeric episode. Only the Studio view is rendered. Use a new
folder for the frames. FFmpeg is optional and only needed for encoding.

```bash
"./Cubix Studio.command" --run runs/film --movie-frames runs/film/frames
ffmpeg -framerate 30 -i runs/film/frames/%04d.png -c:v libx264 -crf 16 -pix_fmt yuv420p -movflags +faststart -n runs/film/demo.mp4
```

After running the fixed batch and the walkthrough once, compare the measured
Swift episode to the corresponding headless world (pass a single dataset directory).

```bash
python tests/check_studio.py runs/film/datasets/* runs/studio
```


## Integration checks

From the same Bash environment, point `SCENE` to a saved editor folder with one fixed
SO-101. Choose fresh run paths. The first command tests drag, recording, training,
evaluation and project reopening. The vision check runs the camera calibration and
saves one episode. The Python check runs in a separate process to load the Steel C
bindings and evaluates the estimated coordinates against the original placements.

```bash
CUBIX_WORLD_CHECK="$SCENE" "$STEEL_METAL_PATH/Tools/gpu_lock.sh" cubix studio --run runs/check-editor
CUBIX_VISION_CHECK=1 "$STEEL_METAL_PATH/Tools/gpu_lock.sh" cubix studio --run runs/check-vision
"$STEEL_METAL_PATH/Tools/gpu_lock.sh" python tests/check_vision.py runs/check-vision
CUBIX_TRACK_CHECK=1 "$STEEL_METAL_PATH/Tools/gpu_lock.sh" cubix studio --run runs/check-pull
```

To test goal transitions with SwiftUI mounted, then verify separate Start and Goal
poses, scoring, camera persistence, RGB training, live control and video timing, run

```bash
CUBIX_AUTHOR_CHECK=window "$STEEL_METAL_PATH/Tools/gpu_lock.sh" cubix studio --run runs/check-transitions
CUBIX_AUTHOR_CHECK=1 "$STEEL_METAL_PATH/Tools/gpu_lock.sh" cubix studio --run runs/check-authoring
"$STEEL_METAL_PATH/Tools/gpu_lock.sh" python tests/check_authoring.py runs/check-authoring
```

For a self-contained placement check, run either command below. Each builds a scene,
duplicates and removes a prop, captures Build, Task and Goal views, trains four
worlds, reopens the saved snapshot and checks both original and resampled evaluation.
The tray check also records a demonstration. Look under `projects/check-*` for images.

```bash
CUBIX_GOAL_CHECK=1 "$STEEL_METAL_PATH/Tools/gpu_lock.sh" cubix studio --run runs/check-bowl
CUBIX_GOAL_CHECK=tray "$STEEL_METAL_PATH/Tools/gpu_lock.sh" cubix studio --run runs/check-tray
python tests/check_placement.py runs/check-bowl
python tests/check_placement.py runs/check-tray
```

To capture the combined walkthrough, set `CUBIX_TOUR_DIR` to a new directory inside an
existing parent alongside `CUBIX_WORLD_CHECK`. Encode the generated `%05d.png` files
at 30 fps. The sequence shows separate experiments and varies playback speed.
