import Assets
import Collision
import Foundation
import Scene
import Solver
import SteelViewer
import simd

/// An RGB observer uses the current pose of the same session as the external view.
@MainActor
final class Wrist {
    private let mount: Int
    private let lens: Transform
    private let compiled: CompiledScene
    let fov: Float

    init(scene: URL, compiled: CompiledScene, mount override: Int? = nil) throws {
        let xml = try XMLDocument(contentsOf: scene, options: [.nodeLoadExternalEntitiesNever])
        guard let body = override ?? compiled.body(named: "wrist_camera"),
              let camera = try xml.nodes(forXPath: "//body[@name='wrist_camera']/camera[@name='wrist_rgb']").first as? XMLElement
        else { throw ViewerError.load("Missing wrist_rgb") }
        func values(_ key: String) -> [Float] {
            (camera.attribute(forName: key)?.stringValue ?? "").split(separator: " ").compactMap { Float($0) }
        }
        let p = values("pos"), q = values("quat")
        guard p.count == 3, q.count == 4, let angle = values("fovy").first, (1..<180).contains(angle)
        else { throw ViewerError.load("Invalid camera calibration") }
        self.compiled = compiled
        mount = body
        fov = angle
        lens = Transform(position: SIMD3(p[0], p[1], p[2]),
                         rotation: simd_quatf(ix: q[1], iy: q[2], iz: q[3], r: q[0]).normalized)
    }

    func apply(_ stage: ViewerStage, session: SimulationSession) throws {
        try apply(stage, poses: session.bodyPoses())
    }

    func pose(_ poses: [Transform]) throws -> Transform {
        guard poses.indices.contains(mount) else { throw ViewerError.rendering("Missing camera pose") }
        return compiled.descriptionFramePose(poses[mount], steelBody: mount) * lens
    }

    func apply(_ stage: ViewerStage, poses: [Transform]) throws {
        let pose = try pose(poses)
        let eye = pose.position + stage.player.renderScene.worldOffsets[0]
        stage.renderer.verticalFieldOfView = fov
        stage.renderer.nearClipDistance = 0.004
        stage.renderer.farClipDistance = 12
        stage.renderer.setCamera(position: eye, target: eye + pose.rotation.act(SIMD3(0, 0, -1)),
                                 up: pose.rotation.act(SIMD3(0, 1, 0)))
    }
}

/// A diagnostic probe of the final pose. The Python solver samples forces before integration.
struct ObjectProbe {
    let compiled: CompiledScene
    let cube, bowl, fixed, moving: Int
    let binding: RigidContactBinding
    let producer: RigidContactCPUProducer

    init(_ compiled: CompiledScene) throws {
        guard let cube = compiled.body(named: "cube"), let bowl = compiled.body(named: "bowl"),
              let fixed = compiled.body(named: "gripper"), let moving = compiled.body(named: "moving_jaw_so101_v1"),
              fixed != moving, let binding = compiled.contacts else { throw ViewerError.load("Invalid tabletop geometry") }
        self.compiled = compiled
        self.cube = cube
        self.bowl = bowl
        self.fixed = fixed
        self.moving = moving
        self.binding = binding
        producer = try binding.makeCPUProducer()
    }

    func sample(_ poses: [Transform], expected: [[Float]]) throws -> (Float, Bool, Bool) {
        guard expected.count == 2, expected.allSatisfy({ $0.count == 3 }),
              poses.indices.contains(cube), poses.indices.contains(bowl)
        else { throw ViewerError.load("Missing object poses") }
        var peak: Float = 0
        for (i, body) in [cube, bowl].enumerated() {
            let position = compiled.descriptionFramePose(poses[body], steelBody: body).position
            let reference = SIMD3(expected[i][0],expected[i][1],expected[i][2])
            let deviation = simd_distance(position, reference)
            guard deviation.isFinite else { throw ViewerError.load("Invalid pose") }
            peak = max(peak, deviation)
        }
        let (neighbors, _) = try contacts(poses)
        return (peak, neighbors == [fixed, moving], neighbors == [bowl])
    }

    func contacts(_ poses: [Transform]) throws -> (Set<Int>, Bool) {
        var supported = false
        let input = zip(binding.bodyTargets, poses).map { BodyPoseRecord(body: $0, position: $1.position, rotation: $1.rotation) }
        let stream = try producer.detect(poses: BodyPoseStream(records: input), capacity: 512)
        func owner(_ shape: Int32) -> Int {
            shape < 0 ? -1 : Int(compiled.model.contactBodyOfShape[Int(shape)])
        }
        var neighbors = Set<Int>()
        for contact in stream.records.prefix(stream.count) {
            let a = owner(contact.shapeA), b = owner(contact.shapeB)
            if (a == bowl && b == -1) || (a == -1 && b == bowl) { supported = true }
            if a == cube { neighbors.insert(b) }
            if b == cube { neighbors.insert(a) }
        }
        return (neighbors, supported)
    }
}
