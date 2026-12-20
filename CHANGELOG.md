# Changelog

## Cubix Studio v0.2.0-preview.1 (build 5)

- Extended start checks to partially covered links and enclosed props.
  Blocked placements name both items and keep the prior pose. The footer
  displays the app bundle build number.
- Removed automatic arm selection and checked start geometry during editing,
  after reopening and across all reset worlds. Added repair copies and a
  separate visual warning during Play for links missing collision shapes.
- Added one native workspace for Build, Task, Demonstrate, Train and Evaluate.
- Preserved scene versions, task identities, archived weights and recordings.
- Added editable object poses, camera selection, wrist video playback and
  comparison of the same controller across compatible starts.
- Reported per-object movement and success counts for trajectory searches.
- Updated the SO-101 and bowl collision geometry for newly created scenes.
- Added first-launch source builds, versioned local packaging and a
  portable test workflow. See [preview notes](docs/RELEASE.md) for limits.
