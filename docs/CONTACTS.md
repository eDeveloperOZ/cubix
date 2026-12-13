# SO-101 contacts in Studio

## Reproduce on Apple silicon

Run from the Cubix checkout with the regular development setup.

```sh
./tests/contacts.sh --compare
```

The comparison reads the old MJCF from local commit `bcaf9c3`. For a shallow
checkout, `./tests/contacts.sh` runs just the current probes and grasp.
The script compiles a Swift diagnostic against the pinned editor and solver.
It writes disposable scenes, commands, measured poses and a summary under
`runs/contacts.*`. Each Metal run acquires the shared Steel lock separately.
No window, optimizer or model selection is involved. Set
`CUBIX_CONTACT_CATALOG` to a rebuilt app's `Contents/Resources/tabletop`
to exercise its bundled files directly.

The fixture imports `base.xml` with a fixed root and `bowl.xml` as authored,
both with automatic ground disabled. It uses the editor worktable and 30 mm
cube with the Cubix default placements. The six parallel probes use the
live description. The single-world pick and place uses a saved and reopened
scene. Comparison also runs all six probes on the legacy scene and on an
upgraded copy and compares the latter's measured poses against live import.

## Existing scenes

Studio stores per-instance descriptions with geometry in `scene.bin`.
Rebuilding the app changes newly inserted assets. Existing scenes retain
their saved contacts. To explicitly replace the stock collision sets in a
separate editable scene, point the tool at a disposable scene folder
containing `editor.json`, `scene.json` and `scene.bin`.

```sh
./tests/contacts.sh --upgrade runs/legacy-scene
```

Open the resulting `upgraded` folder as a new scene and review placements
before creating a new task. The tool preserves entity IDs, transforms,
supports, visuals, joints and solver settings. It requires one legacy arm
and one bowl and checks their body and joint identities, shape dimensions,
poses, groups and exclusions. Use it only for stock assets. Matching
descriptions can still contain custom physical settings. It replaces the
entire collision and filter sets on these two entities. It refuses an
existing destination or a second upgrade. It does not transfer project
history, goals, recordings or learned weights. New contacts can change
trajectories even with identical commands.

For a recorded action batch use a local copy of a standard scene with
one arm, cube and free bowl. Supply JSON with an `actions` array in
[frame][world][joint] order, six absolute radians in the preset's order.

```sh
./tests/contacts.sh --replay runs/scene runs/commands.json
```

## Diagnosis and change

The old robot had two arm capsules and two pad boxes. The STL visuals
had both contact flags off. The wrist, palm, finger shafts and camera
could overlap a wall while the pads missed it. The old free 90 g bowl
already had a cylinder and 16 tilted boxes, with an opening. Its wall
reached about 40.3 mm versus a 41.5 mm visual lip. Both saved layouts
and fresh imports used group 1. The only two old exclusions were between
adjacent robot links. Neither filtering nor a fixed bowl explained the miss.

The canonical MJCF now includes 20 hidden robot shapes, including the
arm backs, motors, wrist, palm, both finger supports and camera housing.
It retains the pad poses and friction. The wall reaches 41.6 mm with
3.8 mm normal thickness. All bowl shapes use a 3 mm detection gap and
zero surface margin, allowing earlier candidate generation on fast
approaches. The bottom remains 5 mm high. There are 44 scene shapes
including floor and furniture, with 60 robot-only exclusions.
`cubix.catalog.prepare` supplies both Studio assets from this same source.

The tool uses `SteelEnvironment` and `JointDriver` with the object task
settings from `World.preview`, 30 Hz commands, 16 control and physics
substeps (1/480 s) and 48 iterations. Steel Metal advances the bodies.
The CPU contact producer uses the same compiled binding and measured
poses at reset and after each command. Counts are frames with at least
one candidate pair, including proximity within the gap. They give no
impulse magnitude. Peak geometric depth uses the two transformed local
witnesses, both thicknesses and the world normal. XY motion tracks the
free bowl's frame origin.

The separate visual check transforms original STL vertices of the two
arm links, wrist, gripper and moving jaw into the moving bowl frame.
It measures distance inside the revolved OBJ section. It omits camera
primitives, triangle interiors, angular faceting and intervals between
30 Hz samples. The collision proxies are approximate and the base and
shoulder remain outside this contact model.

## Measured on M1, 2026-12-13

Each probe uses 120 commands. Overlap counts use a 0.5 mm reporting cutoff.
The last three probes each had zero such samples after the change.

| Probe | Old overlap frames | New contact frames | New peak bowl XY (mm) | New peak shape depth (mm) |
| --- | ---: | ---: | ---: | ---: |
| Rest | 0 | 0 | <0.001 | 0 |
| Through opening | 0 | 0 | <0.001 | 0 |
| Press bottom | 0 | 39 | 0.155 | 0.102 |
| Side push | 36 | 40 | 42.547 | 0.004 |
| Palm | 62 | 69 | 1.224 | 0.100 |
| Wrist | 37 | 40 | 0.014 | 0.112 |

The pad bottom reached 12.90 mm inside the opening and 5.07 mm during
the press. The legacy side push moved the bowl 30.75 mm. The old wrist
probe had zero reported contacts despite the overlap. The unchanged
`cubix.tabletop.assess` passed the 248-command grasp, with 67 bilateral
frames, a 62.35 mm lift, release above the bowl and a settled cube.
The cube rested tilted with its center 24.59 mm above the bowl origin.

A separate local diagnostic replayed 180 saved commands in 16 worlds.
The legacy training layout reproduced every recorded Float32 joint value.
There was no arm–bowl contact on that layout before or after the change.
Additional cube contacts changed joint motion by up to 0.1083 rad after
upgrade. The current editor layout had moved the bowl. Applying those
same commands there was a counterfactual replay. Overlap above 0.5 mm
fell from 269 to 1 of 2,896 world samples including resets. Contact
samples rose from 386 to 422. Single-world evaluation matched the
corresponding batch world exactly and moved the bowl 56.69 mm versus
38.00 mm before.

A fast squeeze still produced 2.00 mm sampled visual overlap in world 9
at frame 142. Peak proxy depth increased from 1.29 to 4.91 mm at the
new fixed finger root, then fell to 0.067 mm the next frame. This is
a remaining high-speed limitation. Check substep contacts on a reduced
squeeze case before changing solver settings or promising continuous
collision prevention. No private project or recording is needed for the
public fixture.
