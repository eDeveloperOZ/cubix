import Assets
import Collision
import Foundation
import Scene
import Solver
import SteelViewer
import simd

extension Bundle {
    static var module: Bundle {
        let dir = ProcessInfo.processInfo.environment["STEEL_METAL_RESOURCES"] ?? ""
        return Bundle(path: dir + "/steel-viewer_SteelViewerEditor.bundle") ?? .main
    }
}

struct Input: Decodable {
    let actions: [Batch]
}

struct Sample: Encodable {
    let q: [Float]
    let bodies: [[Float]]
    var bowlLinks = [String]()
    var cubeLinks = [String]()
    var pairs = Set<String>()
    var depthMM: Float = 0
    var deepest: String?
}

struct Probe {
    static let names = ["base", "upper_arm", "lower_arm", "wrist", "gripper",
                        "moving_jaw_so101_v1", "wrist_camera", "Cube", "bowl"]
    let compiled: CompiledScene
    let binding: RigidContactBinding
    let producer: RigidContactCPUProducer
    let ids: [Int]

    let labels: [String]

    init(_ model: CompiledScene, description: SceneDescription) throws {
        // For this all-group-one, single-leaf scene Steel emits one template
        // collider per authored shape, in order. Check the mapping before use.
        let owners = model.model.contactBodyOfShape
        guard owners.count == description.shapes.count else { throw RuntimeError.invalid("shape count") }
        for (i, shape) in description.shapes.enumerated() {
            let body = Int(owners[i])
            guard shape.collisionGroup == 1, body < 0 || model.sceneBodyOfSteelBody[body] == shape.body
            else { throw RuntimeError.invalid("shape mapping " + shape.name) }
        }
        labels = description.shapes.map(\.name)
        guard let binding = model.contacts else { throw RuntimeError.invalid("contact binding") }
        self.binding = binding
        producer = try binding.makeCPUProducer()
        compiled = model
        ids = try Self.names.map {
            guard let id = model.body(named: $0) else { throw RuntimeError.invalid("missing body " + $0) }
            return id
        }
    }

    func sample(_ poses: [Transform], _ q: Batch) throws -> [Sample] {
        let n = compiled.worldCount, stride = poses.count / n
        guard poses.count == binding.bodyTargets.count, stride > 0 else { throw RuntimeError.invalid("poses") }
        let records = zip(binding.bodyTargets, poses).map { BodyPoseRecord(body: $0, position: $1.position, rotation: $1.rotation) }
        let stream = try producer.detect(poses: BodyPoseStream(records: records), capacity: 512 * n)
        guard stream.count == stream.candidateCount else { throw RuntimeError.invalid("contact overflow") }
        var rows = (0..<n).map { w in
            Sample(q: q[w], bodies: ids.map {
                let i = w * stride + $0
                let t = compiled.descriptionFramePose(poses[i], steelBody: i)
                let p = t.position, r = t.rotation.vector
                return [p.x, p.y, p.z, r.x, r.y, r.z, r.w]
            })
        }
        func owner(_ s: Int32) -> Int { s < 0 ? -1 : Int(compiled.model.contactBodyOfShape[Int(s)]) }
        for c in stream.records.prefix(stream.count) {
            let w = Int(c.worldIndex), a = owner(c.shapeA), b = owner(c.shapeB)
            guard a >= 0, b >= 0 else { continue }
            let first = compiled.bodyNames[compiled.sceneBodyOfSteelBody[a]]
            let second = compiled.bodyNames[compiled.sceneBodyOfSteelBody[b]]
            if first == "Cube" || second == "Cube" { rows[w].cubeLinks.append(first == "Cube" ? second : first) }
            guard first == "bowl" || second == "bowl" else { continue }
            let other = first == "bowl" ? second : first
            rows[w].bowlLinks.append(other)
            guard other != "Cube" && other != "Worktable" else { continue }
            let arm = first == "bowl" ? c.shapeB : c.shapeA
            let bowl = first == "bowl" ? c.shapeA : c.shapeB
            let pair = labels[Int(arm)] + "/" + labels[Int(bowl)]
            rows[w].pairs.insert(pair)
            let pa = poses[w * stride + a].point(c.pointA)
            let pb = poses[w * stride + b].point(c.pointB)
            let depth = c.thicknessA + c.thicknessB - simd_dot(c.normal, pb - pa)
            if depth * 1000 > rows[w].depthMM {
                rows[w].depthMM = depth * 1000
                rows[w].deepest = pair
            }
        }
        return rows
    }
}

func run(_ scene: EditorScene, input: Input, output: URL) throws {
    guard let worlds = input.actions.first?.count, worlds > 0 else { throw RuntimeError.invalid("empty trace") }
    let d = scene.description
    for pair in d.excludedShapePairs {
        let a = d.shapes[pair.a], b = d.shapes[pair.b]
        guard let first = a.body, let second = b.body,
              ![first, second].contains(where: { ["bowl", "Cube"].contains(d.bodies[$0].name) })
        else { throw RuntimeError.invalid("unexpected filter " + a.name + "/" + b.name) }
    }
    print("Shapes", d.shapes.count, "excluded", d.excludedShapePairs.count, "groups", Set(d.shapes.map(\.collisionGroup)))
    var probe: Probe?
    let env = try SteelEnvironment(description: d, joints: SO101.joints, worlds: worlds) { content, model in
        probe = try Probe(model, description: d)
        content.frameDt = 1 / 30
        content.substeps = 16
        content.controlSubsteps = 16
        content.options.iterations = 48
    }
    guard let probe else { throw RuntimeError.invalid("probe") }
    let start = try env.reset()
    print(worlds, "worlds", env.session.solverPath, "dt", env.session.solverDt)
    guard abs(env.session.solverDt - 1 / Float(480)) < 1e-8 else { throw RuntimeError.invalid("step size") }
    var frames = [try probe.sample(env.session.bodyPoses(), start)]
    for step in input.actions {
        let measured = try env.step(step)
        frames.append(try probe.sample(env.session.bodyPoses(), measured))
    }
    let data = try JSONEncoder().encode(frames)
    try data.write(to: output, options: .withoutOverwriting)
}
