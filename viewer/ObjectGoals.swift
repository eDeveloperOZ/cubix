import Collision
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
    // Optional fields omitted when nil to preserve v1 scene/task SHA-256 identity.
    var relativeTo: UUID? = nil
    var requireContact: Bool? = nil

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

extension Array where Element == ObjectGoal {
    var usesRelativeChannels: Bool {
        contains { $0.relativeTo != nil || $0.requireContact == true }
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
// (or relative to a reference entity's live pose) with its transformed start.
struct ObjectProbeBatch {
    struct Target {
        let body: Int
        let expected: ScenePose
        let referenceBody: Int?
        let relativeExpected: ScenePose?
        let requireContact: Bool
    }
    let compiled: CompiledScene
    let targets: [Target]
    let hand: Int?
    let usesRelativeChannels: Bool
    private let binding: RigidContactBinding?
    private let producer: RigidContactCPUProducer?

    private static func scenePose(_ t: Transform) -> ScenePose {
        ScenePose(position: SIMD3<Double>(t.position), rotation: simd_quatd(vector: SIMD4<Double>(t.rotation.vector)))
    }

    init(_ scene: EditorScene, _ goals: [ObjectGoal], _ compiled: CompiledScene, _ poses: [Transform]) throws {
        self.compiled = compiled
        hand = compiled.body(named: "gripper")
        usesRelativeChannels = goals.usesRelativeChannels

        func bodyIndex(for id: UUID) throws -> (SceneEntity, Int) {
            guard let item = scene.entity(id), item.model.bodies.count == 1 else {
                throw ViewerError.load("Missing goal or reference object")
            }
            let index = scene.entities.prefix { $0.id != id }.reduce(0) { $0 + $1.model.bodies.count }
            return (item, compiled.steelBodyOfSceneBody[index])
        }

        func authoredGoalPose(for id: UUID, item: SceneEntity, body: Int) -> ScenePose {
            let initial = Self.scenePose(compiled.descriptionFramePose(poses[body], steelBody: body))
            if let matched = goals.first(where: { $0.id == id }) {
                let change = matched.apply(to: item).placement * item.placement.inverse
                return change * initial
            }
            return initial
        }

        targets = try goals.map { goal in
            let (item, body) = try bodyIndex(for: goal.id)
            guard item.kind == .object, item.fixedBase != true else {
                throw ViewerError.load("Missing movable goal object")
            }
            let expected = authoredGoalPose(for: goal.id, item: item, body: body)
            if let refID = goal.relativeTo {
                guard refID != goal.id else { throw ViewerError.load("Object cannot reference itself") }
                let (refItem, refBody) = try bodyIndex(for: refID)
                let refExpected = authoredGoalPose(for: refID, item: refItem, body: refBody)
                return Target(
                    body: body, expected: expected, referenceBody: refBody,
                    relativeExpected: refExpected.inverse * expected,
                    requireContact: goal.requireContact == true)
            }
            return Target(
                body: body, expected: expected, referenceBody: nil,
                relativeExpected: nil, requireContact: goal.requireContact == true)
        }

        if usesRelativeChannels, let contacts = compiled.contacts {
            binding = contacts
            producer = try contacts.makeCPUProducer()
        } else {
            binding = nil
            producer = nil
        }
    }

    func sample(_ poses: [Transform]) -> [[Float]] {
        let worlds = compiled.worldCount
        let stride = poses.count / worlds
        var worldContacts = [Set<SIMD2<Int>>](repeating: [], count: worlds)
        if usesRelativeChannels, let binding, let producer {
            let input = zip(binding.bodyTargets, poses).map {
                BodyPoseRecord(body: $0, position: $1.position, rotation: $1.rotation)
            }
            if let stream = try? producer.detect(poses: BodyPoseStream(records: input), capacity: 512 * worlds),
                stream.count == stream.candidateCount
            {
                func owner(_ s: Int32) -> Int {
                    s < 0 ? -1 : Int(compiled.model.contactBodyOfShape[Int(s)])
                }
                for c in stream.records.prefix(stream.count) {
                    let a = owner(c.shapeA), b = owner(c.shapeB)
                    let w = Int(c.worldIndex)
                    if w >= 0 && w < worlds {
                        worldContacts[w].insert(SIMD2(min(a, b), max(a, b)))
                    }
                }
            }
        }
        return (0..<worlds).map { world in
            var row = [Float]()
            for target in targets {
                let i = world * stride + target.body
                let pose = Self.scenePose(compiled.descriptionFramePose(poses[i], steelBody: i))
                let expected: ScenePose
                let reportedPosition: SIMD3<Double>
                if let refBody = target.referenceBody, let relExpected = target.relativeExpected {
                    let refIndex = world * stride + refBody
                    let refPose = Self.scenePose(compiled.descriptionFramePose(poses[refIndex], steelBody: refIndex))
                    expected = refPose * relExpected
                    reportedPosition = (refPose.inverse * pose).position
                } else {
                    expected = target.expected
                    reportedPosition = pose.position
                }
                let cosine = abs(simd_dot(pose.rotation.vector, expected.rotation.vector))
                let angle = Float(2 * acos(min(1, cosine)) * 180 / Double.pi)
                let distance = Float(simd_distance(pose.position, expected.position) * 1000)
                let approach = hand.map {
                    simd_distance(poses[world * stride + $0].position, SIMD3<Float>(pose.position))
                } ?? 0
                let p = SIMD3<Float>(reportedPosition)
                if usesRelativeChannels {
                    let hasContact: Bool
                    if let refBody = target.referenceBody {
                        hasContact = worldContacts[world].contains(SIMD2(min(target.body, refBody), max(target.body, refBody)))
                    } else {
                        hasContact = worldContacts[world].contains(where: { $0.x == target.body || $0.y == target.body })
                    }
                    row += [p.x, p.y, p.z, distance, angle, approach, hasContact ? 1 : 0]
                } else {
                    row += [p.x, p.y, p.z, distance, angle, approach]
                }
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
