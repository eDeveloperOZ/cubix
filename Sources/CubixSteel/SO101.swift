import Assets
import Collision
import Foundation
import Scene
import Solver
import SteelViewer
import simd

/// Tabletop preset only. No scene, body handles or labels cross the policy boundary.
struct SO101 {
    static let joints = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    static let tcpOffset = SIMD3<Double>(0.007, -0.00022, -0.091)  // provisional, metres
    let environment: SteelEnvironment
    let base: ScenePose
    let camera: FixedSensorCamera
    private let compiled: CompiledScene
    private let chain: [SceneDescription.Joint]
    private let contacts: TabletopContacts
    private let cube, gripper: Int

    init(scene: URL, cubeXYMM: SIMD2<Double>) throws {
        let xml = try XMLDocument(contentsOf: scene, options: [.nodeLoadExternalEntitiesNever])
        for bowl in try xml.nodes(forXPath: "/mujoco/worldbody/body[@name='bowl']") { bowl.detach() }
        var layout = try MJCFImporter().load(xml: xml.xmlData, base: scene.deletingLastPathComponent()).scene
        let base = try layout.placeFreeBody("cube", relativeTo: "base", xyMM: cubeXYMM)
        self.base = base
        let hinges = try Self.joints.map { name -> SceneDescription.Joint in
            guard let joint = layout.joints.first(where: { $0.name == name }), joint.kind == .revolute,
                  joint.dofs.count == 1, simd_distance(joint.dofs[0].axis, SIMD3(0, 0, 1)) < 1e-8
            else { throw RuntimeError.invalid("expected local +Z hinge " + name) }
            return joint
        }
        guard hinges.first?.parent == layout.body(named: "base"),
              zip(hinges, hinges.dropFirst()).allSatisfy({ $0.child == $1.parent }),
              hinges[4].child == layout.body(named: "gripper"),
              hinges[5].child == layout.body(named: "moving_jaw_so101_v1")
        else { throw RuntimeError.invalid("SO-101 chain") }
        chain = Array(hinges.prefix(5))
        camera = FixedSensorCamera(id: "fixed_table", eye: SIMD3(base.act(SIMD3(0.62, -0.62, 0.47))),
                                   target: SIMD3(base.act(SIMD3(0.12, 0, 0.19))), verticalFOV: 39)
        var model: CompiledScene?
        environment = try SteelEnvironment(description: layout, joints: Self.joints, worlds: 1) { content, compiled in
            model = compiled
            // Studio placement and tabletop schedule, one absolute setpoint per frame.
            content.frameDt = 1 / 30
            content.substeps = 16
            content.controlSubsteps = 16
            content.options.iterations = 48
            content.capacity = SteelCapacity(maxRowsPerWorld: 256, maxContactPairsPerWorld: 96)
        }
        guard let model, let cube = model.body(named: "cube"), let gripper = model.body(named: "gripper")
        else { throw RuntimeError.invalid("missing SO-101 bodies") }
        self.cube = cube
        self.gripper = gripper
        compiled = model
        contacts = try TabletopContacts(model, cube: cube)
    }

    // Independent forward pass through the imported hinges using measured
    // radians, including both attachment transforms. Jaw opening is not a link.
    func forwardTCP(_ q: [Float]) throws -> SIMD3<Double> {
        guard q.count == Self.joints.count, q.allSatisfy(\.isFinite) else { throw RuntimeError.invalid("measured joints") }
        var pose = base
        for (joint, angle) in zip(chain, q) {
            let turn = ScenePose(rotation: simd_quatd(angle: Double(angle), axis: joint.dofs[0].axis))
            pose = pose * joint.parentFrame * turn * joint.childFrame.inverse
        }
        return pose.act(Self.tcpOffset) * 1000
    }

    struct Measurement: Encodable {
        let frame: Int
        let time_s: Double
        let q_rad: [Float]
        let gripper_rad: Float
        let gripper_body_mm, tcp_mm, cube_mm, fk_tcp_mm: SIMD3<Double>
        let gripper_wxyz, cube_wxyz: SIMD4<Double>
        let robot_cube_contact, robot_table_contact, cube_table_contact: Bool
    }

    private func measure(poses: [Transform], joints q: [Float]) throws -> Measurement {
        let flags = try contacts.detect(poses)
        let fk = try forwardTCP(q)
        func pose(_ i: Int) -> ScenePose {
            let t = compiled.descriptionFramePose(poses[i], steelBody: i)
            return ScenePose(position: SIMD3(t.position), rotation: simd_quatd(vector: SIMD4(t.rotation.vector)))
        }
        func wxyz(_ pose: ScenePose) -> SIMD4<Double> {
            let q = pose.rotation
            return SIMD4(q.real, q.imag.x, q.imag.y, q.imag.z)
        }
        let hand = pose(gripper), box = pose(cube)
        let session = environment.session
        return Measurement(frame: session.frame, time_s: session.time, q_rad: q, gripper_rad: q[5],
                           gripper_body_mm: hand.position * 1000, tcp_mm: hand.act(Self.tcpOffset) * 1000,
                           cube_mm: box.position * 1000, fk_tcp_mm: fk,
                           gripper_wxyz: wxyz(hand), cube_wxyz: wxyz(box),
                           robot_cube_contact: flags.robotCube, robot_table_contact: flags.robotTable,
                           cube_table_contact: flags.cubeTable)
    }
}

// Like Studio's placement probe, query SteelCollision at the sampled pose.
// A producer record is geometric contact within Steel's configured margins.
// It does not measure impulse or cover motion between sampled poses.
private struct TabletopContacts {
    let binding: RigidContactBinding
    let producer: RigidContactCPUProducer
    enum Owner { case robot, cube, table, floor }
    let owners: [Owner]

    init(_ model: CompiledScene, cube: Int) throws {
        guard let binding = model.contacts, binding.worldCount == 1,
              binding.scene.colliders.count == model.model.contactBodyOfShape.count,
              binding.bodyTargets.count == model.sceneBodyOfSteelBody.count
        else { throw RuntimeError.invalid("missing contact binding") }
        self.binding = binding
        producer = try binding.makeCPUProducer()
        // In the bowl-free preset all static non-plane colliders are the
        // tabletop and its legs. Reject unexpected moving bodies.
        let robot = Set(["base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper",
                         "moving_jaw_so101_v1", "wrist_camera"])
        owners = try model.model.contactBodyOfShape.enumerated().map { index, owner -> Owner in
            if owner == -1 { return binding.scene.colliders[index].isInfinitePlane ? .floor : .table }
            if Int(owner) == cube { return .cube }
            guard model.sceneBodyOfSteelBody.indices.contains(Int(owner)),
                  robot.contains(model.bodyNames[model.sceneBodyOfSteelBody[Int(owner)]])
            else { throw RuntimeError.invalid("unexpected collider") }
            return .robot
        }
        guard owners.contains(.robot), owners.contains(.cube), owners.contains(.table)
        else { throw RuntimeError.invalid("incomplete contact geometry") }
    }

    func detect(_ poses: [Transform]) throws -> (robotCube: Bool, robotTable: Bool, cubeTable: Bool) {
        guard poses.count == binding.bodyTargets.count, !poses.isEmpty else { throw RuntimeError.invalid("missing poses") }
        let input = zip(binding.bodyTargets, poses).map { BodyPoseRecord(body: $0, position: $1.position, rotation: $1.rotation) }
        let stream = try producer.detect(poses: BodyPoseStream(records: input), capacity: 512)
        guard stream.count == stream.candidateCount else { throw RuntimeError.invalid("contact overflow") }
        func owner(_ shape: Int32) throws -> Owner {
            if shape == -1 { return .floor }
            guard owners.indices.contains(Int(shape)) else { throw RuntimeError.invalid("contact shape") }
            return owners[Int(shape)]
        }
        var robotCube = false, robotTable = false, cubeTable = false
        for c in stream.records.prefix(stream.count) {
            switch (try owner(c.shapeA), try owner(c.shapeB)) {
            case (.robot, .cube), (.cube, .robot): robotCube = true
            case (.robot, .table), (.table, .robot): robotTable = true
            case (.cube, .table), (.table, .cube): cubeTable = true
            default: break
            }
        }
        return (robotCube, robotTable, cubeTable)
    }
}

extension SO101 {
    struct Rollout {
        var observations = [CameraObservation]()
        var frames = [Measurement]()
        var actions = [[Float]]()
    }

    /// Observe frame k before choosing command k. The terminal sample is
    /// recorded but never passed to the controller. Keep one serial owner.
    @MainActor
    func rollout(cameraID: String, command: (CameraObservation) throws -> [Float]) throws -> Rollout {
        let session = environment.session
        let sensor = try HeadlessSensor(session: session, cameras: [camera], id: cameraID)
        var q = try environment.reset()[0]
        var result = Rollout()
        for k in 0...60 {
            let poses = session.bodyPoses()
            let frame = try measure(poses: poses, joints: q)
            guard frame.frame == k, abs(frame.time_s - Double(k) / 30) < 1e-5 else {
                throw RuntimeError.invalid("simulation clock")
            }
            let image = try sensor.observe(poses: poses, joints: q)
            result.observations.append(image)
            result.frames.append(frame)
            if k < 60 {
                let action = try command(image)
                q = try environment.step([action])[0]
                result.actions.append(action)
            }
        }
        return result
    }
}
