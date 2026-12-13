import Assets
import Foundation
import Solver
import Scene
import SteelViewer

// Caller owns the callback for the duration of cubix_view. The callback receives only
// the selected joints in task order and returns absolute position commands in radians.
public typealias Policy = @convention(c) (
    UnsafePointer<Float>, UnsafeMutablePointer<Float>, Int32
) -> Int32

struct Trace: Decodable {
    let joints: [String]
    let fps: Double
    let substeps: Int
    let q: [[Float]]
    var action: [[Float]]
    let iterations: Int?
    let objects: [[[Float]]]?
    let contacts: [[Bool]]?
}

private struct Failure: Error {
    let message: String
    init(_ message: String) { self.message = message }
}

final class Driver: Controller {
    var trace: Trace
    let policy: Policy?
    let dofs: [Int]
    let coordinates: [Int]
    var observation: [Float]
    var targets: [Float]
    var frame = 0
    var failed = false

    init(_ trace: Trace, _ compiled: CompiledScene, policy: Policy?) throws {
        self.trace = trace
        self.policy = policy
        let model = compiled.model
        let indices = try trace.joints.map { name -> (Int, Int) in
            guard let dof = compiled.dof(ofJoint: name),
                  let index = model.jointQdStart.indices.first(where: {
                      $0 + 1 < model.jointQdStart.count && Int(model.jointQdStart[$0]) == dof
                          && Int(model.jointQdStart[$0 + 1]) == dof + 1
                  }) else { throw Failure("Unknown or non-scalar joint " + name) }
            return (dof, Int(model.jointQStart[index]))
        }
        dofs = indices.map { $0.0 }
        coordinates = indices.map { $0.1 }
        observation = Array(repeating: 0, count: dofs.count)
        targets = Array(repeating: 0, count: dofs.count)
    }

    func prepare(for layout: ControlLayout) throws {
        try layout.validate(dofs: dofs, for: "Cubix")
        frame = 0
        failed = false
    }

    func control(_ time: ControlTime, state: ControlState, commands: ControlCommands) {
        guard !failed, frame < trace.action.count else { return }
        if let policy {
            for i in dofs.indices { observation[i] = state.q(world: 0, coordinate: coordinates[i]) }
            let count = Int32(dofs.count)
            let status = observation.withUnsafeBufferPointer { input in
                targets.withUnsafeMutableBufferPointer { output in
                    policy(input.baseAddress!, output.baseAddress!, count)
                }
            }
            guard status == 0, targets.allSatisfy({ $0.isFinite }) else {
                failed = true
                return
            }
        }
        for i in dofs.indices {
            let value = policy == nil ? trace.action[frame][i] : targets[i]
            commands.setTargetPosition(value, world: 0, dof: dofs[i])
        }
        frame += 1
    }
}

@MainActor
private func run(scene: URL, file: URL, policy: Policy?, window: Bool, seconds: Double) throws {
    let trace = try JSONDecoder().decode(Trace.self, from: Data(contentsOf: file))
    let width = trace.joints.count
    guard width > 0, Set(trace.joints).count == width, !trace.action.isEmpty,
          trace.q.count == trace.action.count + 1,
          (trace.action + trace.q).allSatisfy({ $0.count == width }) else {
        throw Failure("Invalid replay dimensions")
    }
    var binding: CompiledScene?
    var content: SimulationContent
    if let iterations = trace.iterations {
        guard (1...256).contains(iterations), (1...64).contains(trace.substeps), (1...240).contains(trace.fps),
              trace.objects?.count == trace.q.count, trace.contacts?.count == trace.action.count,
              trace.contacts?.allSatisfy({ $0.count == 5 }) == true else { throw Failure("Invalid tabletop trace") }
        let asset = try MJCFImporter().load(scene)
        content = try SimulationContent.asset(asset, name: "Cubix tabletop") { compiled in
            binding = compiled
            return try Driver(trace, compiled, policy: policy)
        }
        content.visuals.camera = VisualCamera(eye: SIMD3(0.86, -0.76, 0.68), target: SIMD3(0.16, 0, 0.31), fieldOfView: 38)
        content.frameDt = 1 / Float(trace.fps)
        content.controlSubsteps = trace.substeps
        content.substeps = trace.substeps
        content.options.iterations = iterations
        content.capacity = SteelCapacity(maxRowsPerWorld: 256, maxContactPairsPerWorld: 96)
    } else {
        let source = try SteelScene.load(from: scene)
        let (description, _) = try NewtonSceneConversion.description(of: source, lenient: false)
        content = try SimulationContent.description(description) { try Driver(trace, $0, policy: policy) }
    }
    guard let driver = content.controller as? Driver, content.substeps == trace.substeps,
          abs(Double(content.frameDt) * trace.fps - 1) < 1e-5 else { throw Failure("Timing mismatch") }
    let session = try SimulationSession(content: content, backend: .metal)
    if window {
        let stage = try ViewerStage.session(session, of: content, playing: true, drawsCollision: false)
        if let binding, ProcessInfo.processInfo.environment["CUBIX_WRIST"] == "1" {
            let wrist = try Wrist(scene: scene, compiled: binding)
            try wrist.apply(stage, session: session)
            stage.beforeFrame = { [weak stage] in
                guard let stage else { return }
                try? wrist.apply(stage, session: session)
            }
        }
        if let error = ViewerWindow.run(stage: stage, title: policy == nil ? "Cubix • Replay" : "Cubix • MLX",
                                        options: WindowOptions(quitAfter: seconds > 0 ? seconds : nil)) {
            throw Failure(error)
        }
        guard !driver.failed, stage.player.status.error == nil else { throw Failure("Viewer simulation failed") }
        print("Cubix viewer ran \(driver.frame) control frames")
        return
    }
    let probe = try binding.map(ObjectProbe.init)
    var capture: HeadlessCapture?
    var camera: Wrist?
    var output: URL?
    if let binding, let directory = ProcessInfo.processInfo.environment["CUBIX_CAPTURE"] {
        output = URL(fileURLWithPath: directory)
        let stage = try ViewerStage.session(session, of: content, playing: false, drawsCollision: false)
        capture = HeadlessCapture(stage: stage, width: 720, height: 480)
        camera = try Wrist(scene: scene, compiled: binding)
    }
    for pass in 1...2 {
        if pass == 2 { try session.reset() }
        var peak: Float = 0, objectError: Float = 0
        var held = 0, consecutive = 0, settled = 0, contactDifferences = 0
        for frame in trace.q.indices {
            if frame > 0 {
                if pass == 1, let capture { try capture.step() } else { try session.step() }
            }
            if let probe, let objects = trace.objects, let contacts = trace.contacts {
                let (error, fingers, bowl) = try probe.sample(session.bodyPoses(), expected: objects[frame])
                objectError = max(objectError, error)
                if frame > 0 {
                    let row = contacts[frame-1]
                    if (row[0] && row[1] && !row[2] && !row[3]) != fingers { contactDifferences += 1 }
                }
                consecutive = fingers && objects[frame][0][2] - objects[0][0][2] >= 0.02 ? consecutive + 1 : 0
                held = max(held, consecutive)
                settled = bowl ? settled + 1 : 0
            }
            if pass == 1, let capture, let camera, let output, frame % 4 == 0 {
                try camera.apply(capture.stage, session: session)
                try capture.writePNG(to: output.appendingPathComponent(String(format: "wrist_%04d.png", frame)))
            }
            guard !driver.failed, driver.frame == frame else { throw Failure("Control step failed") }
            for i in driver.coordinates.indices {
                let delta = abs(session.state.q[driver.coordinates[i]] - trace.q[frame][i])
                guard delta.isFinite else { throw Failure("Invalid state") }
                peak = max(peak, delta)
            }
        }
        print("Cubix pass \(pass), peak joint deviation \(peak) rad")
        if probe != nil {
            print("Objects: peak \(objectError) m, held \(held), settled \(settled), contact differences \(contactDifferences)")
            guard objectError < 0.001, held >= Int(trace.fps), settled >= Int(trace.fps) else {
                throw Failure("Tabletop trajectory or contact check failed")
            }
        }
        guard peak < 1e-4 else { throw Failure("Viewer diverged from the Python rollout") }
    }
}

@_cdecl("cubix_view")
public func cubixView(_ folder: UnsafePointer<CChar>, _ file: UnsafePointer<CChar>,
                      _ policy: Policy?, _ window: Int32, _ seconds: Double) -> Int32 {
    guard Thread.isMainThread else { return 2 }
    do {
        try MainActor.assumeIsolated {
            try run(scene: URL(fileURLWithPath: String(cString: folder)),
                    file: URL(fileURLWithPath: String(cString: file)), policy: policy,
                    window: window != 0, seconds: seconds)
        }
        return 0
    } catch {
        FileHandle.standardError.write(Data("Cubix: \(error)\n".utf8))
        return 1
    }
}
