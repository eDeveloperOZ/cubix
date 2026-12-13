import Foundation
import Scene
import Solver
import SteelViewer
import SteelViewerRender
import simd

extension World {
    var editingGoals: Bool { mode == "Task" && task.objects != nil }

    func showTarget(_ goal: Bool) throws {
        guard editingGoals else { return }
        try preview(1, goal: goal)
        if !goal { goalSelection = nil }
        status =
            goal
            ? "Select an object, then click a surface. Esc cancels selection."
            : "Start is read-only. Switch to Goal to place objects."
    }

    func selectGoal(_ id: UUID?) throws {
        guard let id else {
            goalSelection = nil
            return
        }
        guard movable.contains(where: { $0.id == id }) else {
            goalSelection = nil
            status = "Select a movable object to define a goal."
            return
        }
        if !showingGoal { try showTarget(true) }
        goalSelection = id
    }

    func editProp(_ id: UUID, pose: PropPose) throws {
        let goal = editingGoals && showingGoal
        guard goal || mode == "Build" && editor.preview == nil else {
            throw ViewerError.load("Choose Goal before editing.")
        }
        let layout = goal ? try goalScene() : editor.scene
        guard let item = layout.entity(id), item.kind == .object else {
            throw ViewerError.load("Select a scene object.")
        }
        let next = try pose.applying(to: item)
        try AuthoringGeometry.validate(next, in: layout)
        if goal {
            var target = task.objects?.first(where: { $0.id == id }) ?? ObjectGoal(item)
            target.position = next.position
            target.rotation = next.rotationDegrees
            try setObject(target)
            status = "\(item.name) goal updated · Start is unchanged"
        } else {
            editor.select(id)
            try editor.configureSelection(
                position: next.position, rotation: next.rotationDegrees, fixed: next.fixedBase, size: next.boxSize)
            status = "\(item.name) positioned in world coordinates"
        }
    }

    func clickProp(_ ray: PointerRay) throws {
        let goal = editingGoals && showingGoal
        let layout = goal ? try goalScene() : editor.scene
        let selected = goal ? goalSelection : editor.selectedID
        if !goal, selected.flatMap({ layout.entity($0) })?.kind != .object {
            try editor.click(ray)
            return
        }
        let view = goal ? stage : editor.stage
        guard let view, let playback = goal ? session : (editor.stage.player as? SessionPlayer)?.session else { return }
        let render = view.player.renderScene
        let map = playback.content.solverBodyOfDescriptionBody
        let poses = goal ? playback.bodyPoses() : editor.displayedPoses
        let hit = render.visuals.pick(
            origin: ray.origin, direction: ray.direction, poses: poses, offsets: render.worldOffsets,
            accepts: { _, _ in true })
        let touched = hit.flatMap { map.firstIndex(of: $0.body) }.flatMap { layout.entity(forBody: $0) }
        guard let selected, let active = layout.entity(selected) else {
            try selectGoal(touched?.id)
            return
        }
        if touched?.id == selected {
            if goal { goalSelection = nil } else { editor.select(nil) }
            return
        }
        var destination: SIMD3<Double>
        if let hit, let touched, goal || !editor.placeOnFloor {
            if touched.kind == .robot {
                if !goal {
                    editor.select(touched.id)
                    return
                }
                throw ViewerError.load("Choose a table, floor or object surface.")
            }
            destination = try AuthoringGeometry.destination(SIMD3(hit.point), on: touched)
        } else {
            let eye = ray.origin - render.worldOffsets[0]
            guard ray.direction.z < -1e-6, eye.z >= 0 else { throw ViewerError.load("Choose a visible surface.") }
            destination = SIMD3(eye - ray.direction * (eye.z / ray.direction.z))
            destination.z = 0
        }
        var pose = PropPose(active)
        pose.millimeters = destination * 1000
        try editProp(selected, pose: pose)
        if goal { goalSelection = nil } else { editor.select(nil) }
    }

    func moveTarget(_ id: UUID, by delta: Int) throws {
        guard var targets = task.objects, let index = targets.firstIndex(where: { $0.id == id }),
            targets.indices.contains(index + delta)
        else { return }
        targets.swapAt(index, index + delta)
        task.objects = targets
    }
}
