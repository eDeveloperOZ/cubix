import AppKit
import Assets
import Foundation
import Scene
import Solver
import SteelViewer
import SwiftUI

typealias Request = @convention(c) () -> Int32

struct StudioConfig: Decodable {
    let scene, projects: String
    let joints: [String]
    let fps, iterations, substeps: Int
    let demos: [[Int]]
    let trained, calibrated: Bool
    let validation: [[Int]]
    let low, high: [Int]
    let movie: String?
    let lift_m, hold_s, settle_s: Double
}

struct Reply: Codable {
    var action: [[Float]]?
    var message, path: String?
    var success, above_bowl_at_release, settled: Bool?
    var peak_mm: Double?
    var bilateral_frames: Int?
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
    @Published var recordVideo = false
    @Published var calibrated = false
    @Published var fitting = false
    var calibrationTimer: Timer?
    private var sensor: HeadlessCapture?
    private var captured = false
    #if NATIVE
    let transfer: Transfer
    private var video: Recording?
    #endif
    var planned = [Int]()
    @Published var corrections = 0
    @Published var message = ""
    @Published var picture: CGImage?
    @Published var running = false
    @Published var result: Reply?
    @Published var frame = 0
    @Published var saved: String?
    var timer: Timer?
    private var capture: HeadlessCapture!
    var stage: ViewerStage { capture.stage }
    private var session: SimulationSession!
    private var camera: Wrist!
    private var probe: ObjectProbe!
    private var driver: Driver!
    var recordedActions: [[Float]] { driver.trace.action }
    private var q = [[Float]](), xyz = [[[Float]]](), flags = [[Bool]]()
    private var base: SimulationContent!
    var total: Int { driver?.trace.action.count ?? 0 }

    init(folder: URL, callback: @escaping Request) throws {
        self.folder = folder
        self.callback = callback
        config = try JSONDecoder().decode(StudioConfig.self, from: Data(contentsOf: folder.appendingPathComponent("config.json")))
        scene = URL(fileURLWithPath: config.scene)
        #if NATIVE
        transfer = try Transfer(folder:scene.deletingLastPathComponent(),
            run:URL(fileURLWithPath:config.projects).deletingLastPathComponent(),low:config.low,high:config.high)
        try FileManager.default.createDirectory(at:transfer.run,withIntermediateDirectories:true)
        #endif
        trained = config.trained
        calibrated = config.calibrated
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
        #if NATIVE
        if op == "score" {
            try video?.finish()
            let result = try transferResult(xyz:xyz,flags:flags)
            var data = try JSONSerialization.jsonObject(with:JSONEncoder().encode(result)) as! [String:Any]
            data["mm"] = mm
            data["model"] = model
            data["corrections"] = corrections
            try JSONSerialization.data(withJSONObject:data).write(to:transfer.run.appendingPathComponent("latest.json"),options:.atomic)
            return result
        }
        return try transferRequest(op)
        #else
        var input: [String: Any] = ["op": op, "mm": mm, "model": model, "demo": demo]
        if op == "retarget" { input["mm"] = planned }
        input["video"] = captured
        input["corrections"] = corrections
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
        #endif
    }

    func train() throws {
        let reply = try request("train")
        trained = true
        model = "XY"
        try reset()
        message = reply.message ?? "Model ready"
    }

    func select(_ name: String) throws {
        if (name == "XY" || name == "Track") && !trained { mode = "Train"; return }
        model = name
        try reset()
    }

    func save() throws {
        guard result != nil else { return }
        #if NATIVE
        guard let adapter = Adapter() else { throw ViewerError.load("LeRobot export requires the optional Python adapter") }
        let url = transfer.run.appendingPathComponent("datasets/"+UUID().uuidString)
        let arguments = ["tabletop",scene.deletingLastPathComponent().path,url.path,video?.url.path ?? ""]
        let episode: [String:Any] = ["q":q,"action":driver.trace.action,"position":xyz,"demo":demo]
        let payload = try JSONSerialization.data(withJSONObject:episode)
        if NSApp.isRunning {
            fitting = true
            message = "Exporting LeRobot episode…"
            Task.detached { [self] in
                let result = Result { try adapter.call(arguments,payload:payload) }
                await MainActor.run {
                    fitting = false
                    switch result {
                    case .success: saved = url.path; message = "Saved " + url.lastPathComponent
                    case .failure(let error): message = String(describing:error)
                    }
                }
            }
        } else {
            _ = try adapter.call(arguments,payload:payload)
            saved = url.path
            message = "Saved " + url.lastPathComponent
        }
        #else
        let reply = try request("export")
        saved = reply.path
        message = reply.message ?? "Saved"
        #endif
    }

    // A second renderer observes the same metal session. It never advances physics.
    private func snapshot(_ file: String) throws {
        guard let sensor else { throw ViewerError.load("No wrist renderer") }
        try sensor.stage.player.renderScene.update(poses: session.bodyPoses())
        try camera.apply(sensor.stage, session: session)
        let rgb = try sensor.render()
        guard rgb.bytesPerRow == 640 * 4 else { throw ViewerError.load("Unexpected row stride") }
        #if NATIVE
        if file.hasPrefix("wrist-") { try video?.append(rgb.pixels,step:frame) }
        else {
            let point = try Transfer.centroid(rgb.pixels)
            if file.hasPrefix("grid-") { transfer.calibration.append(point) }
            else if file.hasPrefix("test-") { transfer.validation.append(point) }
            else { transfer.live = point }
        }
        #else
        try Data(rgb.pixels).write(to: folder.appendingPathComponent(file + ".bgra"))
        #endif
    }

    private func calibrationImage(_ i: Int) throws {
        mm = config.demos[i]
        try reset()
        try snapshot("grid-\(i)")
        message = "Wrist calibration · \(i+1) / \(config.demos.count)"
    }

    private func fitCamera(at original: [Int]) throws {
        mm = original
        let reply = try request("calibrate")
        calibrated = true
        trained = true
        model = "Vision"
        try reset()
        message = reply.message ?? "Vision ready"
    }

    // Yield to the UI between renders. Integration checks step the same operations synchronously.
    func calibrate(timed: Bool = false) throws {
        guard !fitting else { return }
        #if NATIVE
        transfer.calibration = []
        transfer.validation = []
        #endif
        fitting = true
        let original = mm
        if !timed {
            defer { mm = original; fitting = false }
            for i in config.demos.indices { try autoreleasepool { try calibrationImage(i) } }
            try fitCamera(at: original)
            return
        }
        var index = 0
        calibrationTimer = Timer.scheduledTimer(withTimeInterval: 0.04, repeats: true) { [weak self] timer in
            MainActor.assumeIsolated {
                guard let self else { timer.invalidate(); return }
                do {
                    if index < self.config.demos.count {
                        try self.calibrationImage(index)
                        index += 1
                    } else {
                        timer.invalidate()
                        self.fitting = false
                        try self.fitCamera(at: original)
                    }
                } catch {
                    timer.invalidate()
                    self.fitting = false
                    self.mm = original
                    try? self.reset()
                    self.message = String(describing: error)
                }
            }
        }
    }

    func checkVision(tour: Tour? = nil) throws {
        try calibrate()
        for (i, placement) in config.validation.enumerated() {
            mm = placement
            try reset()
            try snapshot("test-\(i)")
        }
        print(try request("testVision").message ?? "")
        mm = config.validation[1]
        recordVideo = true
        try reset(play: true, timed: false)
        while running {
            try autoreleasepool {
                if tour != nil { wrist = frame < 140 }
                try advance()
                if frame.isMultiple(of: 2) {
                    try tour?.shot(stage, "Find the red cube from a wrist image",
                        "25 calibration images   /   known bowl position   /   2× playback")
                }
            }
        }
        wrist = false
        guard result?.success == true else { throw ViewerError.load("Vision transfer failed") }
        print("Vision transfer:", message)
        #if NATIVE
        if ProcessInfo.processInfo.environment["CUBIX_STANDALONE_CHECK"] == "1" {
            guard let video else { throw RuntimeError.invalid("missing wrist movie") }
            try FileManager.default.copyItem(at: video.url, to: transfer.run.appendingPathComponent("wrist.mp4"))
            return
        }
        #endif
        try save()
        print("Recording:", saved ?? "")
    }

    func reset(play: Bool = false, timed: Bool = true) throws {
        stop()
        #if NATIVE
        video = nil
        #endif
        captured = false
        planned = mm
        corrections = 0
        if play && model == "Vision" {
            try reset()
            try snapshot("input")
        }
        frame = 0
        result = nil
        saved = nil
        message = model == "Demo" ? "Fixed script · use Train to adapt to new positions" : "Ready for a new transfer"
        #if NATIVE
        video = play && recordVideo ? try Recording(url:folder.appendingPathComponent(UUID().uuidString+".mp4"),fps:config.fps) : nil
        #endif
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
        sensor = nil
        capture = nil
        session = try SimulationSession(content: content, backend: .metal)
        let stage = try ViewerStage.session(session, of: content, playing: false, drawsCollision: false)
        capture = HeadlessCapture(stage: stage, width: 1080, height: 720)
        if recordVideo || model == "Vision" || fitting {
            let observer = try ViewerStage.session(session, of: content, playing: false, drawsCollision: false)
            sensor = HeadlessCapture(stage: observer, width: 640, height: 360)
        }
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
            if config.movie == nil && timed {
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

    #if NATIVE
    func followWrist() throws {
        guard wrist else { return }
        try camera.apply(stage,session:session)
        stage.beforeFrame = { [weak self] in
            guard let self else { return }
            try? self.camera.apply(self.stage,session:self.session)
        }
    }
    #endif

    func render() throws {
        if wrist { try camera.apply(capture.stage, session: session) }
        else if frame == 0 || config.movie != nil { capture.stage.resetCamera() }
        if config.movie != nil { picture = try capture.image() }
        else { objectWillChange.send() }
    }

    // Follow the tabletop state during approach. After grasp the cube is
    // expected to move, so only the destination may change during carry.
    private func retarget() throws {
        guard let pos = xyz.last, frame > 0, frame < 154, frame % 3 == 0 else { return }
        var proposal = planned
        for i in (frame < 75 ? 0 : 2)..<4 {
            let coordinate = (1000 * pos[i/2][i%2]).rounded()
            guard let value = Int(exactly: coordinate) else { throw ViewerError.simulation("Invalid position") }
            guard (config.low[i]...config.high[i]).contains(value) else {
                message = "Outside work area · retaining last plan"
                return
            }
            proposal[i] = value
        }
        guard proposal != planned else { return }
        planned = proposal
        guard let next = try request("retarget").action, next.count == total else {
            throw ViewerError.load("Invalid target update")
        }
        // Smooth the command transition and keep every already applied action intact.
        for i in frame..<total {
            let weight = min(1, Float(i - frame + 1) / 6)
            for j in config.joints.indices {
                let old = driver.trace.action[i][j]
                driver.trace.action[i][j] = old + weight * (next[i][j] - old)
            }
        }
        corrections += 1
        message = "Updated plan · \(corrections) corrections"
    }

    func checkTracking(tour: Tour? = nil) throws {
        try train()
        mm = [215,-55,215,85]
        model = "Track"
        try reset(play: true, timed: false)
        let player = stage.player
        let eye = SIMD3<Float>(0.615,-0.055,0.255) + player.renderScene.worldOffsets[0]
        func ray(_ delta: Float) -> PointerRay {
            PointerRay(origin: eye, direction: SIMD3(-0.385,delta,delta == 0 ? 0 : 0.004), eye: eye, forward: SIMD3(-1,0,0))
        }
        while running {
            if frame == 5 && !player.grab(ray(0)) { throw ViewerError.load("Cube missed") }
            if (5..<25).contains(frame) { player.drag(ray(min(Float(frame-4) * 0.001, 0.013))) }
            if frame == 25 { player.release() }
            try advance()
            let note = frame < 26 ? "Simulated pull during approach" : "State feedback   /   "+String(corrections)+" trajectory updates"
            try tour?.shot(stage, running ? "Adapt to a moving cube" : message, note, hold: running ? 1 : 48)
        }
        print("Pull test", planned, corrections, message)
        #if NATIVE
        if ProcessInfo.processInfo.environment["CUBIX_STANDALONE_CHECK"] != "1" { try save() }
        #else
        try save()
        #endif
        guard corrections > 0, abs(planned[1]-mm[1]) >= 6, result?.success == true else {
            throw ViewerError.load("Correction failed or disturbance too small")
        }
    }

    func advance() throws {
        if model == "Track" { try retarget() }
        if recordVideo { try snapshot("wrist-\(frame)") }
        try capture.step()
        frame += 1
        guard driver.frame == frame else { throw ViewerError.simulation("Missed control frame") }
        try sample()
        try render()
        if frame == total {
            stop()
            captured = recordVideo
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
            try runStudio(folder: URL(fileURLWithPath: String(cString: folder)), callback: callback)
        }
        return 0
    } catch {
        FileHandle.standardError.write(Data("Cubix Studio: \(error)\n".utf8))
        return 1
    }
}

@MainActor
func runStudio(folder: URL, callback: @escaping Request) throws {
    _ = NSApplication.shared
    #if NATIVE
    let intro = LaunchPanel.start()
    defer { intro?.finish() }
    #endif
    let studio = try Studio(folder: folder, callback: callback)
    defer { studio.calibrationTimer?.invalidate(); studio.stop() }
    #if NATIVE
    if ProcessInfo.processInfo.environment["CUBIX_STANDALONE_CHECK"] == "1", Adapter() != nil {
        throw RuntimeError.invalid("Python adapter available in standalone check")
    }
    if ProcessInfo.processInfo.environment["CUBIX_TRANSFER_CHECK"] == "1" {
        try studio.checkTransfer()
        return
    }
    if CommandLine.arguments.contains("--pick") {
        try studio.tutorial(wrist:CommandLine.arguments.contains("--wrist"))
        return
    }
    #endif
    if ProcessInfo.processInfo.environment["CUBIX_TRACK_CHECK"] == "1" {
        try studio.checkTracking()
    } else if ProcessInfo.processInfo.environment["CUBIX_VISION_CHECK"] == "1" {
        try studio.checkVision()
    } else if let path = studio.config.movie {
        try studio.movie(to: URL(fileURLWithPath: path))
    } else {
        let world = try World(studio, projects: URL(fileURLWithPath: studio.config.projects))
        defer { world.stop(); world.editor.stopPreview() }
        #if NATIVE
        if ProcessInfo.processInfo.environment["CUBIX_JOB_CHECK"] == "1" {
            try world.checkJob(studio)
            return
        }
        if let id = ProcessInfo.processInfo.environment["CUBIX_REOPEN_CHECK"] {
            try world.checkReopen(id)
            return
        }
        #endif
        if let check = ProcessInfo.processInfo.environment["CUBIX_AUTHOR_CHECK"], ["1", "window"].contains(check) {
            try world.checkAuthoring(studio, window: check == "window")
            return
        }
        if let check = ProcessInfo.processInfo.environment["CUBIX_GOAL_CHECK"], ["1","tray"].contains(check) {
            try world.checkPlacement()
            return
        }
        if let url = ProcessInfo.processInfo.environment["CUBIX_WORLD_CHECK"] {
            let tour = try ProcessInfo.processInfo.environment["CUBIX_TOUR_DIR"].map { try Tour(URL(fileURLWithPath: $0)) }
            try world.check(URL(fileURLWithPath: url),tour:tour)
            if let tour {
                try studio.checkVision(tour:tour)
                studio.recordVideo = false
                try studio.checkTracking(tour:tour)
            }
            return
        }
        #if NATIVE
        let workspace = Workspace(world)
        if let command = ProcessInfo.processInfo.environment["CUBIX_WORKSPACE_CHECK"], try workspace.checkWorkspace(command) { return }
        #endif
        ViewerWindow.run(title: "Cubix Studio") { window in
            #if NATIVE
            CubixStudio.menu(window)
            workspace.install(window)
            DispatchQueue.main.async { intro?.ready() }
            world.worlds = World.defaultCount
            #endif
            if let raw = ProcessInfo.processInfo.environment["CUBIX_QUIT_AFTER"],
               let seconds = Double(raw), seconds > 0 {
                DispatchQueue.main.asyncAfter(deadline: .now() + seconds) { window.close() }
            }
            #if NATIVE
            return WorkspaceView(workspace, studio).preferredColorScheme(.dark)
            #else
            return WorldView(w: world, s: studio).preferredColorScheme(.dark)
            #endif
        }
    }
}
