import Foundation
import SteelViewer

// Keep the checkpoint, cameras, task and physics assets bound to the training
// snapshot. Import only movable poses from the selected workspace revision.
extension EditorScene {
    func applyingStartPoses(from current: EditorScene) throws -> EditorScene {
        try StartGeometry.validate(current)
        guard entities.count == current.entities.count else {
            throw ViewerError.load(
                "Objects were added or removed. Replay the original scene or restore the same objects.")
        }
        var result = self
        var moved = [UUID]()
        for source in entities {
            guard let item = current.entity(source.id), item.kind == source.kind,
                source.fixedBase == item.fixedBase, source.boxSize == item.boxSize,
                source.catalogSource == item.catalogSource, source.support == item.support,
                source.model.bodies.map(\.name) == item.model.bodies.map(\.name),
                source.model.joints.map(\.name) == item.model.joints.map(\.name),
                source.model.sameContacts(as: item.model)
            else {
                throw ViewerError.load("Restore the original objects, collision shapes, sizes and supports before testing this layout.")
            }
            if item.position == source.position && item.rotationDegrees == source.rotationDegrees { continue }
            guard source.kind == .object, source.fixedBase != true, source.model.bodies.count == 1,
                source.model.joints.first?.kind == .free
            else {
                throw ViewerError.load(
                    "Only movable objects can change pose. Restore \(source.name) or replay the original.")
            }
            guard
                result.configure(
                    source.id, position: item.position, rotation: item.rotationDegrees,
                    fixed: source.fixedBase, size: source.boxSize)
            else {
                throw ViewerError.load("Check the placement of \(source.name) in Build.")
            }
            moved.append(source.id)
        }
        // Check the final arrangement, so swapping two props is allowed.
        for id in moved {
            if let item = result.entity(id) { try AuthoringGeometry.validate(item, in: result) }
        }
        try StartGeometry.validate(result)
        return result
    }
}

extension Workspace {
    func useCurrentLayout(_ url: URL, for experiment: NativeExperiment) throws {
        let current = try EditorScene.load(from: url)
        let layout = try world.scene.applyingStartPoses(from: current)
        let source = experiment.project
        let candidate = try Project(
            directory: url, names: source.names, limits: source.bounds.map { $0.map(Double.init) })
        guard candidate.fps == source.fps else { throw ViewerError.load("The simulation frame rate has changed.") }
        // The placement planner reads the object's start XY from editor.json.
        // Rebuild its geometry without changing the learned release correction.
        if let placement = world.task.placement {
            experiment.planner = try PlacementPlan(
                placement, project: candidate,
                folder: experiment.model.deletingLastPathComponent())
        }
        world.scene = layout
        world.varyEvaluation = false
        try world.preview(1)
        world.status = "Current object poses · Original task and cameras"
    }
}

enum StartLayout { case original, current, shuffledControl }

struct EvaluationResult {
    let success: Bool
    let reward: Float

    var summary: String {
        let value = reward.formatted(.number.precision(.fractionLength(3)))
        return (success ? "Passed" : "Missed") + " · " + value
    }
}
