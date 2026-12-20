# Cubix Studio v0.2.0-preview.1 (build 5)

Local Developer Preview candidate for Apple silicon. The intended tag is
`v0.2.0-preview.1`. The local disk image is
`Cubix-Studio-v0.2.0-preview.1-build5-arm64.dmg`. No public artifact,
Developer ID signature or notarization accompanies this candidate.

## Start validation in build 5

The template opens with no selection. Select the arm deliberately before
moving it. An invalid edit leaves the previous pose in place. A saved
intersection opens in Build with the bodies identified and Play disabled.
Move one item clear, or choose **Open saved experiment → Repair a copy**
to work separately. Saved weights retain the original scene identity.
A blocked start cannot run, even when testing an edited layout.

Start checks use individual collision shapes at the initial joint poses.
Studio checks visible link surfaces even if a collider covers only part
of a link. It tests separate walls and bottoms to preserve the open cavity.
The footer shows the bundle build number. To check placement in the
template, select SO-101 and click the red cube. The selection changes to
Cube and both positions stay fixed. With Cube selected, click near the
inside edge of the bowl to see the warning. Click the flat center to
place it inside.

Checks cover visual triangles against supported primitives. They assume
closed meshes for containment. They do not resolve arbitrary mesh pairs
or add dynamic collision shapes to the base or shoulder. Simulation resets are checked in every
world before the first observation. During Build playback a separate
visual warning samples displayed poses four times per second. It cannot
apply forces, detect every fast crossing or change physics in training.
Results from older, intersecting starts should be treated as unreliable.

## Try it

Open the SO-101 template. In Task select Joint reach, choose the wrist
camera as the RGB observation, then record a scripted episode in
Demonstrate. Replay its video and train an RGB policy in Train. Evaluate
the saved policy. To compare starts, return to Build and set the cube's
X to 180 mm. In Evaluate select the original experiment, play it, choose
Test current layout and play again. Read success and reward for each
fixed start. The target in this example is a joint configuration.

For a short simulated transfer from a fresh checkout run
`"./Cubix Pick and Place.command" --wrist`. The tutorial fits four
bundled demonstrations locally on first use. It has a separate controller
from the models in your workspace.

## Compatibility and limits

- The app targets macOS 14 or later. The validation host is an M1 Mac.
  A separate macOS 14 run remains open. See the engineering handoff in
  docs/STATUS.md in the source tree.
- Existing scenes retain their stored collision shapes. Use a copy for
  experiments. Updated SO-101 assets include wrist, finger and palm
  contacts and a thicker bowl lip. Fast squeezes can still overlap the
  visible geometry. Static goal placement cannot guarantee stability.
- A saved trajectory may miss every goal. RGB joint reach does not
  demonstrate grasping. Placement plans a new path at reset using a
  fitted release offset. In one two-world run the fixed start failed
  and moving the cube 6 mm changed the outcome to a pass.
- Archived models keep their training identity. Temporary layout
  evaluation accepts compatible movable props only. Native recordings
  can include H.264 video. NPZ import and LeRobot export require the
  optional Python adapter. Python package and project formats keep
  their own versions.
- Source and binary permissions must be reviewed separately. In
  particular the pinned renderer checkout lacks a package-wide license
  file. See THIRD_PARTY.md before considering redistribution.

## Versioning

`Studio.json` defines Studio's bundle identifier, numeric version, build
and channel. Run `python3 scripts/studio.py check` after changing it.
Increment the build on every candidate. The planned sequence is
`v0.2.0-beta.1`, `v0.2.0-beta.2`, then `v0.2.0` with channel `stable`.
These are planned identifiers only.
