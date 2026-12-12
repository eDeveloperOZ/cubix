# Cubix Studio

Start with the [two launchers](../README.md#quick-start). Studio hosts one SO-101
task in SwiftUI. Both the CLI and Studio use the same [MLX model](../cubix/workspace.py)
and [success criteria](TABLETOP.md#what-is-measured). The Swift controller drives a
Steel Metal session one control step at a time. It sets joint targets and only places
objects at reset. Playback speed depends on the Mac.

## Try a transfer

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

## Files on your Mac

The launchers use `~/.cache/cubix` for verified meshes and a pinned Steel checkout
with its builds. Set an absolute `CUBIX_CACHE` to override the default, or use
`XDG_CACHE_HOME` to change the parent. The launcher uses a local type alias for
SwiftUI State in two files in the pinned cache to support standalone Command Line
Tools. Set `STEEL_METAL_PATH` to use your own compatible checkout without this patch.
The checkout-local `.venv`, `.build` and ignored mesh links are regenerated as needed.
Deleting the cache requires a new download and build. Keep your work in `runs/`
or another durable directory. Local outputs are ignored by Git.

## Numeric recordings

Use **Save LeRobot v3 episode** in Evaluate, then **Show dataset in Finder**.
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
controller, placement and score. This format covers numeric observations only.
Wrist PNG inspection samples and Studio movies are separate. Before sharing, check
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
