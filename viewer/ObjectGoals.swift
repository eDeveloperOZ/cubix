import Foundation
import Scene
import Solver
import SteelViewer
import simd

struct ObjectGoal: Codable, Identifiable, Equatable {
    let id: UUID
    var position, rotation: SIMD3<Double>
    var millimeters = 12
    var degrees = 15
    var matchRotation = true

    init(_ item: SceneEntity) {
        id = item.id
        position = item.position
        rotation = item.rotationDegrees
    }

    func apply(to item: SceneEntity) -> SceneEntity {
        var result = item
        result.position = position
        result.rotationDegrees = rotation
        return result
    }
}

enum GoalKind: String, CaseIterable {
    case objects = "Scene goal"
    case joints = "Joint reach"
    case placement = "Pick & place example"
}

extension Goal {
    var kind: GoalKind {
        if objects != nil { return .objects }
        return placement == nil ? .joints : .placement
    }
}

extension World {
    var movable: [SceneEntity] {
        scene.entities.filter {
            $0.kind == .object && $0.fixedBase != true && $0.model.bodies.count == 1 &&
                $0.model.joints.first?.kind == .free
        }
    }

    func choose(_ kind: GoalKind) throws {
        guard task.kind != kind else { return }
        drafts[task.kind] = task
        if let saved = drafts[kind] {
            task = saved
        } else {
            var next = task
            next.objects = nil
            next.placement = nil
            switch kind {
            case .objects:
                next.objects = []
                next.instruction = "Move the objects to the authored poses"
                next.horizon = 180
                next.hold = 10
            case .joints:
                next.instruction = "Reach and hold the target joint angles"
                next.horizon = 60
                next.hold = 6
            case .placement:
                guard let preset = defaultPlacement else { throw ViewerError.load("Add a calibrated arm, cube and container first") }
                next.placement = preset
                next.horizon = 248
                next.hold = 15
                next.instruction = "Lift the selected cube and release it inside the selected container"
            }
            task = next
        }
        try preview(1)
        status = kind == .objects ? "Choose an object, edit its goal pose and apply. Start stays unchanged." : task.instruction
    }

    func setObject(_ target: ObjectGoal, remove: Bool = false) throws {
        guard var goals = task.objects, movable.contains(where: { $0.id == target.id }),
              target.position.z >= 0, simd_length(target.position) < 1000,
              simd_length(target.rotation) < 10000 else { throw ViewerError.load("Check the target pose") }
        if let i = goals.firstIndex(where: { $0.id == target.id }) {
            if remove { goals.remove(at: i) } else { goals[i] = target }
        } else if !remove { goals.append(target) }
        let previous = task.objects
        task.objects = goals
        do { try preview(1, goal: true) }
        catch { task.objects = previous; throw error }
    }
}

// Resolve each link by instance, then compare the simulated body in world space
// with its transformed start. This preserves the offset from a prop's editing pivot.
struct ObjectProbeBatch {
    struct Target {
        let body: Int
        let expected: Transform
    }
    let compiled: CompiledScene
    let targets: [Target]
    let hand: Int?

    init(_ scene: EditorScene, _ goals: [ObjectGoal], _ compiled: CompiledScene, _ poses: [Transform]) throws {
        self.compiled = compiled
        hand = compiled.body(named: "gripper")
        targets = try goals.map { goal in
            guard let item = scene.entity(goal.id), item.kind == .object,
                  item.model.bodies.count == 1, item.fixedBase != true else {
                throw ViewerError.load("Missing movable goal object")
            }
            let index = scene.entities.prefix { $0.id != goal.id }.reduce(0) { $0 + $1.model.bodies.count }
            let body = compiled.steelBodyOfSceneBody[index]
            let initial = compiled.descriptionFramePose(poses[body], steelBody: body)
            let change = goal.apply(to: item).placement * item.placement.inverse
            return Target(body: body, expected: change.transform * initial)
        }
    }

    func sample(_ poses: [Transform]) -> [[Float]] {
        let stride = poses.count / compiled.worldCount
        return (0..<compiled.worldCount).map { world in
            var row = [Float]()
            for target in targets {
                let i = world * stride + target.body
                let pose = compiled.descriptionFramePose(poses[i], steelBody: i)
                let p = pose.position
                let cosine = abs(simd_dot(pose.rotation.vector, target.expected.rotation.vector))
                let angle = 2 * acos(min(1, cosine)) * 180 / Float.pi
                let distance = simd_distance(p, target.expected.position) * 1000
                let approach = hand.map { simd_distance(poses[world * stride + $0].position, p) } ?? 0
                row += [p.x,p.y,p.z,distance,angle,approach]
            }
            return row
        }
    }
}

extension SceneEntity {
    // Vertical distance from the editing origin to the lowest collision point.
    // Boxes already use their oriented bottom as the pivot in Steel.
    var bottomOffset: Double {
        guard boxSize == nil, let joint = model.joints.first,
              let q = joint.position, q.count == 7 else { return 0 }
        let motion = ScenePose(position: SIMD3(q[0],q[1],q[2]),
                               rotation: simd_quatd(ix:q[3],iy:q[4],iz:q[5],r:q[6]))
        let root = ScenePose(rotation: rotation) * joint.parentFrame * motion * joint.childFrame.inverse
        return model.shapes.compactMap { shape -> Double? in
            let pose = root * shape.pose
            let up = pose.rotation.inverse.act(SIMD3(0,0,1))
            switch shape.geometry {
            case .box(let half):
                return pose.position.z - simd_dot(abs(up),half)
            case .cylinder(let r, let half, _):
                return pose.position.z - abs(up.z)*half - r*hypot(up.x,up.y)
            default: return nil
            }
        }.min() ?? 0
    }
}

extension World {
    func placeTarget(at ray: PointerRay) throws {
        guard var goal = pickingTarget, let item = scene.entity(goal.id),
              let stage, let session, mode == "Task", showingGoal else { return }
        let render = stage.player.renderScene
        let map = session.content.solverBodyOfDescriptionBody
        let hit = render.visuals.pick(origin: ray.origin, direction: ray.direction,
            poses: session.bodyPoses(), offsets: render.worldOffsets, accepts: { _, body in
                guard let i = map.firstIndex(of: body) else { return false }
                return self.scene.entity(forBody: i)?.id != goal.id
            })
        if let hit {
            goal.position = SIMD3<Double>(hit.point)
        } else {
            let eye = ray.origin - render.worldOffsets[0]
            guard ray.direction.z < -1e-6, eye.z >= 0 else { throw ViewerError.load("Choose a visible surface") }
            goal.position = SIMD3<Double>(eye - ray.direction * (eye.z / ray.direction.z))
        }
        goal.position.z = max(0,goal.position.z - goal.apply(to: item).bottomOffset)
        try setObject(goal)
        status = "Target applied. Inspect its position and adjust the values if necessary."
    }
}
