import AppKit
import Assets
import Foundation
import Scene
import Solver
import SteelViewer
import SwiftUI

typealias Request = @convention(c) () -> Int32

struct StudioConfig: Decodable {
    let scene: String
    let joints: [String]
    let fps, iterations, substeps: Int
    let demos: [[Int]]
    let trained: Bool
    let low, high: [Int]
    let movie: String?
    let lift_m, hold_s, settle_s: Double
}

struct Reply: Decodable {
    let action: [[Float]]?
    let message, path: String?
    let success, above_bowl_at_release, settled: Bool?
    let peak_mm: Double?
    let bilateral_frames: Int?
}

@MainActor
final class Studio: ObservableObject {
    let folder: URL
    let callback: Request
    let config: StudioConfig
    let scene: URL
    let modes = ["Build", "Task", "Demonstrate", "Train", "Evaluate"]
    @Published var mode = "Build"
    @Published var mm = [215, -46, 215, 75]
    @Published var demo = 0
    @Published var model = "Demo"
    @Published var trained: Bool
    @Published var wrist = false
    @Published var message = ""
    @Published var picture: CGImage?
    @Published var running = false
    @Published var result: Reply?
    @Published var frame = 0
    @Published var saved: String?
    var timer: Timer?
    private var capture: HeadlessCapture!
    private var session: SimulationSession!
    private var camera: Wrist!
    private var probe: ObjectProbe!
    private var driver: Driver!
    private var q = [[Float]](), xyz = [[[Float]]](), flags = [[Bool]]()
    private var base: SimulationContent!
    var total: Int { driver?.trace.action.count ?? 0 }

    init(folder: URL, callback: @escaping Request) throws {
        self.folder = folder
        self.callback = callback
        config = try JSONDecoder().decode(StudioConfig.self, from: Data(contentsOf: folder.appendingPathComponent("config.json")))
        scene = URL(fileURLWithPath: config.scene)
        trained = config.trained
        if trained {
            model = "XY"
        } else {
            mode = "Train"
            mm = config.demos[0]
        }
        let asset = try MJCFImporter().load(scene)
        var compiledScene: CompiledScene?
        base = try SimulationContent.asset(asset, name: "SO-101") { compiled in
            compiledScene = compiled
            return nil
        }
        guard let compiled = compiledScene else { throw ViewerError.load("Scene not compiled") }
        probe = try ObjectProbe(compiled)
        camera = try Wrist(scene: scene, compiled: compiled)
        base.visuals.camera = VisualCamera(eye: SIMD3(0.75, -0.59, 0.60), target: SIMD3(0.16, 0, 0.34), fieldOfView: 39)
        base.frameDt = 1 / Float(config.fps)
        base.controlSubsteps = config.substeps
        base.substeps = config.substeps
        base.options.iterations = config.iterations
        base.capacity = SteelCapacity(maxRowsPerWorld: 256, maxContactPairsPerWorld: 96)
        try reset()
    }

    func attempt(_ operation: () throws -> Void) {
        do { try operation() } catch {
            stop()
            message = String(describing: error)
        }
    }

    private func request(_ op: String) throws -> Reply {
        var input: [String: Any] = ["op": op, "mm": mm, "model": model, "demo": demo]
        if op == "score" || op == "export" {
            input["q"] = q
            input["position"] = xyz
            input["contacts"] = flags
            input["action"] = driver.trace.action
        }
        try JSONSerialization.data(withJSONObject: input).write(to: folder.appendingPathComponent("input.json"))
        let code = callback()
        let reply = try JSONDecoder().decode(Reply.self, from: Data(contentsOf: folder.appendingPathComponent("output.json")))
        guard code == 0 else { throw ViewerError.load(reply.message ?? "Studio request failed") }
        return reply
    }

    func train() throws {
        let reply = try request("train")
        trained = true
        model = "XY"
        try reset()
        message = reply.message ?? "Model ready"
    }

    func select(_ name: String) throws {
        if name == "XY" && !trained { mode = "Train"; return }
        model = name
        try reset()
    }

    func save() throws {
        guard result != nil else { return }
        let reply = try request("export")
        saved = reply.path
        message = reply.message ?? "Saved"
    }

    func reset(play: Bool = false) throws {
        stop()
        frame = 0
        result = nil
        saved = nil
        message = model == "Demo" ? "Fixed script · use Train to adapt to new positions" : "Ready for a new transfer"
        let actions = play ? try request("plan").action ?? [] : []
        guard !play || (!actions.isEmpty && actions.allSatisfy({ $0.count == config.joints.count })) else {
            throw ViewerError.load("Invalid targets")
        }
        let trace = Trace(joints: config.joints, fps: Double(config.fps), substeps: config.substeps,
                          q: [], action: actions, iterations: config.iterations, objects: nil, contacts: nil)
        let compiled = probe.compiled
        driver = try Driver(trace, compiled, policy: nil)
        var content = base!
        content.controller = driver
        let starts = compiled.model.jointQdStart
        for (n, name) in ["cube_free", "bowl_free"].enumerated() {
            guard let dof = compiled.dofs(ofJoint: name)?.first,
                  let i = starts.indices.first(where: { $0 + 1 < starts.count && Int(starts[$0]) == dof && starts[$0+1] > starts[$0] })
            else { throw ViewerError.load("Missing " + name) }
            let start = Int(compiled.model.jointQStart[i])
            for j in 0...1 {
                let k = 2 * n + j
                content.initialState.q[start+j] += Float(mm[k] - [215,-46,215,75][k]) / 1000
            }
        }
        capture = nil
        session = try SimulationSession(content: content, backend: .metal)
        let stage = try ViewerStage.session(session, of: content, playing: false)
        capture = HeadlessCapture(stage: stage, width: 1080, height: 720)
        q = []
        xyz = []
        flags = []
        try sample()
        for i in 0..<4 where abs(xyz[0][i/2][i%2] * 1000 - Float(mm[i])) > 0.01 {
            throw ViewerError.load("Scene reset mismatch")
        }
        try render()
        if play {
            running = true
            message = "Running on Metal"
            if config.movie == nil {
                timer = Timer.scheduledTimer(withTimeInterval: 1 / Double(config.fps), repeats: true) { [weak self] _ in
                    MainActor.assumeIsolated { self?.attempt { try self?.advance() } }
                }
            }
        }
    }

    func stop() {
        timer?.invalidate()
        timer = nil
        running = false
    }

    private func sample() throws {
        let poses = session.bodyPoses()
        xyz.append([probe.cube, probe.bowl].map {
            let p = probe.compiled.descriptionFramePose(poses[$0], steelBody: $0).position
            return [p.x, p.y, p.z]
        })
        q.append(driver.coordinates.map { session.state.q[$0] })
        if frame > 0 {
            let (touch, supported) = try probe.contacts(poses)
            flags.append([probe.fixed, probe.moving, -1, probe.bowl].map(touch.contains) + [supported])
        }
    }

    func render() throws {
        if wrist { try camera.apply(capture.stage, session: session) }
        else { capture.stage.resetCamera() }
        picture = try capture.image()
    }

    func advance() throws {
        try capture.step()
        frame += 1
        guard driver.frame == frame else { throw ViewerError.simulation("Missed control frame") }
        try sample()
        try render()
        if frame == total {
            stop()
            result = try request("score")
            mode = "Evaluate"
            message = result?.success == true ? "Transfer complete" : "Transfer failed"
        }
    }
}

@_cdecl("cubix_studio")
public func cubixStudio(_ folder: UnsafePointer<CChar>, _ callback: @escaping @convention(c) () -> Int32) -> Int32 {
    guard Thread.isMainThread else { return 2 }
    do {
        try MainActor.assumeIsolated {
            _ = NSApplication.shared
            let studio = try Studio(folder: URL(fileURLWithPath: String(cString: folder)), callback: callback)
            defer { studio.stop() }
            if let path = studio.config.movie {
                try studio.movie(to: URL(fileURLWithPath: path))
            } else {
                ViewerWindow.run(title: "Cubix Studio") { window in
                    if let raw = ProcessInfo.processInfo.environment["CUBIX_QUIT_AFTER"],
                       let seconds = Double(raw), seconds > 0 {
                        DispatchQueue.main.asyncAfter(deadline: .now() + seconds) { window.close() }
                    }
                    return StudioView(s: studio).preferredColorScheme(.dark)
                }
            }
        }
        return 0
    } catch {
        FileHandle.standardError.write(Data("Cubix Studio: \(error)\n".utf8))
        return 1
    }
}
