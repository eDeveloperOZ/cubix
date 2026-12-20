import Foundation
import MLX
import SteelViewer

// Owned by one World. During a background job the UI only observes progress.
// Planning, checkpoint reads and conversions happen at episode boundaries.
final class NativeExperiment {
    let project: Project
    let model: URL
    var planner: PlacementPlan?
    let scratch: URL
    var task: Goal
    var run: URL
    private var policy: LearnedPolicy?
    private var goals = Batch()
    private var rl = FeedbackSearch()
    private var ppo = PPOTrainer()
    private var search = TrajectorySearch()
    private var placement = PlacementSearch()
    private var shuffledControl: ShuffledFrameControl?
    var usedShuffledRGB: Bool { shuffledControl != nil }
    private var bias = Batch()
    private var positions = Batch()
    var kind = "", method = ""
    var manual = false
    var useShuffledRGB = false
    var round = 1
    var recording: Recording?
    var sensor = RGBGrid()
    var image = [Float]()
    var images = Batch()
    var fps: Int { task.kind == .joints ? project.fps : 30 }
    private var target: [Float] { task.target.map(Float.init) }
    private var metadata: [String: String] {
        [
            "task": run.lastPathComponent, "scene": project.scene, "joints": project.names.joined(separator: ","),
            "architecture": method + "-v1", "actions": "absolute radians", "width": String(project.names.count),
            "fps": String(fps), "seed": String(task.placement?.seed ?? 42),
        ]
    }

    init(_ project: Project, task: Goal, model: URL, scratch: URL) {
        self.project = project
        self.task = task
        self.model = model
        self.scratch = scratch
        run = project.directory
    }

    private func file(_ name: String) -> URL { run.appendingPathComponent(name + ".safetensors") }
    private func demos() throws -> [URL] {
        let files = try FileManager.default.contentsOfDirectory(at: run, includingPropertiesForKeys: nil)
        return Array(
            Set(
                files.filter {
                    $0.lastPathComponent.hasPrefix("demo-") && ["npz", "safetensors"].contains($0.pathExtension)
                }
                .map { $0.deletingPathExtension() })
        ).sorted { $0.path < $1.path }
    }

    func summary(_ message: String, success: Int? = nil) throws -> WorldReply {
        let methods =
            task.objects != nil ? ["Trajectory"] : task.placement != nil ? ["Placement"] : ["Imitation", "RL", "PPO"]
        let available = (methods + ["RGB", "ACT"]).filter { FileManager.default.fileExists(atPath: file($0).path) }
        return WorldReply(
            message: message, task: task, policies: available, episodes: try demos().count, success: success)
    }

    func configure(_ newTask: Goal) throws -> WorldReply {
        planner = try newTask.placement.map {
            try PlacementPlan($0, project: project, folder: model.deletingLastPathComponent())
        }
        let directory = try project.configure(newTask)
        task = newTask
        run = directory
        return try summary("Task saved with the scene")
    }

    func load(_ name: String) throws -> LearnedPolicy {
        try LearnedPolicy(
            file(name), kind: name, joints: target.count, horizon: task.horizon,
            identity: ["scene": project.scene, "task": run.lastPathComponent,
                       "joints": project.names.joined(separator: ","), "architecture": name + "-v1"])
    }

    func start(
        _ kind: String, method requested: String, round: Int, initial: Batch, count: Int,
        vary: Bool, manual: Bool
    ) throws -> WorldReply {
        self.kind = kind
        self.round = round
        self.manual = manual
        method = requested
        policy = nil
        shuffledControl = nil
        images.removeAll(keepingCapacity: true)
        image = []
        recording = nil
        goals = Batch(repeating: target, count: count)
        let training = kind == "Train"
        let evaluation = kind == "Evaluate"
        guard count > 0, !training || (2...16).contains(count) else { throw RuntimeError.invalid("world count") }
        if evaluation && (requested == "RGB" || requested == "ACT") {
            let loaded = try load(requested)
            loaded.reset()
            policy = loaded
            if useShuffledRGB {
                guard let cam = loaded.camera else {
                    throw RuntimeError.invalid("Shuffled-RGB control requires a visual checkpoint")
                }
                let recorded = try examples(camera: cam, includeHeldOut: true).flatMap(\.images)
                shuffledControl = try ShuffledFrameControl(frames: recorded, seed: UInt32(task.placement?.seed ?? 42))
            }
            let suffix = shuffledControl != nil ? " · Shuffled-RGB control" : ""
            return WorldReply(message: "Live MLX Swift \(requested) policy" + suffix, camera: loaded.camera)
        }
        if let p = task.placement {
            method = "Placement"
            guard let planner else { throw RuntimeError.invalid("placement configuration") }
            if training {
                bias = placement.offsets(count: count, round: round, seed: p.seed)
            } else if evaluation {
                bias = try load(method).weights["release_mm"]!.rows(width: 2)
            } else {
                bias = [[0, 0]]
            }
            let (xy, shifts, plan) = try planner.plan(
                bias, iteration: training ? round : 0, vary: training || (evaluation && vary))
            positions = xy
            return WorldReply(message: "Placement · round \(round)", plan: plan, shifts: shifts)
        }
        if task.objects != nil {
            method = "Trajectory"
            if evaluation {
                let rows = try load(method).weights["commands"]!.rows(width: target.count)
                return WorldReply(message: "Playing trajectory", plan: rows.map { [$0] })
            }
            if training {
                var baseline = Batch(repeating: initial[0], count: task.horizon)
                if let demo = try examples(camera: nil).first { baseline = demo.actions }
                let plan = search.plan(
                    baseline: baseline, bounds: project.bounds, count: count, round: round, hold: task.hold)
                return WorldReply(message: "Pose search · round \(round)", plan: plan)
            }
            guard manual else { throw RuntimeError.invalid("manual demonstration required") }
        } else if evaluation {
            let loaded = try load(requested)
            loaded.reset()
            policy = loaded
        } else if training && requested == "RL" {
            rl.start(count, round: round)
        } else if training && requested == "PPO" {
            try ppo.start(joints: target.count, round: round)
        } else if training {
            for i in goals.indices {
                let fraction = Float(1 - 0.45 * Double(i) / Double(count - 1))
                for j in target.indices { goals[i][j] = initial[i][j] + (goals[i][j] - initial[i][j]) * fraction }
            }
        }
        return WorldReply(message: kind + " · MLX Swift")
    }

    func act(_ q: Batch, step: Int = 0) throws -> Batch {
        var output: Batch
        if let policy {
            let liveFrame = shuffledControl?.frame(at: step) ?? image
            output = [try policy.action(q[0], goal: target, image: liveFrame)]
        } else if kind == "Train" && method == "RL" {
            output = rl.action(q, goals: goals)
        } else if kind == "Train" && method == "PPO" {
            output = try ppo.act(q, goals: goals)
        } else {
            output = try Feedback(gain: 0.35, limit: 0.05).commands(q, goals: goals)
        }
        for i in output.indices {
            for j in output[i].indices {
                guard output[i][j].isFinite else { throw RuntimeError.invalid("nonfinite prediction") }
                let b = project.bounds[j]
                output[i][j] = Swift.min(b[1], Swift.max(b[0], output[i][j]))
            }
        }
        return output
    }

    private func examples(camera: String?, includeHeldOut: Bool = false) throws -> [Demonstration] {
        var result = [Demonstration]()
        for base in try demos() {
            let split = EpisodeCuration.split(for: base)
            if split == .excluded || (!includeHeldOut && split == .heldOut) { continue }
            var source = base.appendingPathExtension("safetensors")
            if !FileManager.default.fileExists(atPath: source.path) {
                guard let adapter = Adapter() else {
                    throw ViewerError.load("Reading legacy NPZ demonstrations needs Python.")
                }
                source = scratch.appendingPathComponent(UUID().uuidString + ".safetensors")
                _ = try adapter.call(["import", base.appendingPathExtension("npz").path, source.path])
            }
            let (w, info) = try loadArraysAndMetadata(url: source)
            guard w["success"]?.asArray(Float.self) == [1], camera == nil || info["camera"] == camera else {
                continue
            }
            let n = target.count
            let t = task.horizon
            guard let q = w["q"], q.shape == [t + 1, 1, n], let a = w["action"], a.shape == [t, 1, n],
                camera == nil || w["rgb"]?.shape == [t, 1728]
            else { throw RuntimeError.invalid("demo shape") }
            result.append(
                Demonstration(
                    states: Array(q.rows(width: n).dropLast()), actions: a.rows(width: n),
                    goals: Batch(repeating: target, count: t), images: w["rgb"]?.rows(width: 1728) ?? []))
        }
        return result
    }

    private func destination(_ name: String) throws -> URL {
        let url = file(name)
        if FileManager.default.fileExists(atPath: url.path) {
            let history = run.appendingPathComponent("history")
            try FileManager.default.createDirectory(at: history, withIntermediateDirectories: true)
            try FileManager.default.copyItem(
                at: url, to: history.appendingPathComponent(UUID().uuidString + "-" + url.lastPathComponent))
        }
        return url
    }

    func fit(camera: String?, live: Demonstration? = nil, progress: (Int) throws -> Void) throws -> WorldReply {
        method = camera == nil ? "Imitation" : "RGB"
        let examples = try examples(camera: camera)
        let data: Demonstration
        if let live {
            let batches = [live] + examples
            data = try Demonstration(
                states: mergeRollouts(batches.map(\.states), horizon: task.horizon),
                actions: mergeRollouts(batches.map(\.actions), horizon: task.horizon),
                goals: mergeRollouts(batches.map(\.goals), horizon: task.horizon),
                images: [])
        } else {
            data = Demonstration(
                states: examples.flatMap(\.states), actions: examples.flatMap(\.actions),
                goals: examples.flatMap(\.goals), images: examples.flatMap(\.images))
        }
        guard !data.states.isEmpty else {
            throw RuntimeError.invalid("Record a successful episode with this camera first")
        }
        var info = metadata
        if let camera {
            info["camera"] = camera
            info["input"] = "640x360 BGRA top-first, RGB 20x20 block means /255, HWC, q*4"
        }
        let loss = try Cloning.train(data, to: destination(method), metadata: info, progress: progress)
        return try summary("\(method) · \(data.states.count) samples · MSE \(loss)")
    }

    func fitACT(camera: String?, chunkSize: Int = 8, progress: (Int) throws -> Void) throws -> WorldReply {
        method = "ACT"
        let episodes = try examples(camera: camera)
        guard !episodes.isEmpty else {
            throw RuntimeError.invalid(
                camera == nil
                    ? "Record a successful demonstration before training ACT"
                    : "Record a successful RGB episode with this camera before training ACT")
        }
        var info = metadata
        if let camera {
            info["camera"] = camera
            info["input"] = "640x360 BGRA top-first, RGB 20x20 block means /255, HWC, normalized q"
        }
        let loss = try ACTTrainer.train(
            episodes, to: destination("ACT"), metadata: info, chunkSize: chunkSize, progress: progress)
        let frames = episodes.reduce(0) { $0 + $1.states.count }
        let count = episodes.count == 1 ? "1 demo" : "\(episodes.count) demos"
        return try summary("ACT · \(count) (\(frames) frames) · MSE \(loss)")
    }

    func finish(
        states: [Batch], actions: [Batch], samples: [Batch], last: Bool, camera: String,
        progress: (Int) throws -> Void
    ) throws -> WorldReply {
        let n = goals.count
        let width = target.count
        let t = task.horizon
        guard states.count == t + 1, actions.count == t else { throw RuntimeError.invalid("incomplete episode") }
        let objective: Objective
        var arrays: Weights = [
            "q": MLXArray(states.flatMap { $0 }).reshaped(t + 1, n, width),
            "action": MLXArray(actions.flatMap { $0 }).reshaped(t, n, width),
        ]
        if let items = task.objects {
            if items.usesRelativeChannels {
                let tols = try items.map {
                    try RelativePoseTolerance(
                        mm: Double($0.millimeters),
                        degrees: $0.matchRotation ? Double($0.degrees) : nil,
                        requireContact: $0.requireContact == true)
                }
                objective = .relativePoses(tols)
                arrays["samples"] = MLXArray(samples.flatMap { $0 }).reshaped(t + 1, n, items.count, 7)
            } else {
                objective = .poses(
                    items.map { PoseTolerance(mm: $0.millimeters, degrees: $0.matchRotation ? $0.degrees : nil) })
                arrays["samples"] = MLXArray(samples.flatMap { $0 }).reshaped(t + 1, n, items.count, 6)
            }
        } else if task.placement != nil {
            objective = .placement
            arrays["samples"] = MLXArray(samples.flatMap { $0 }).reshaped(t + 1, n, 9)
            if method != "RGB" && method != "ACT", let planner {
                for i in positions.indices {
                    for (j, k) in [0, 1, 3, 4].enumerated() {
                        let measured = Double(samples[0][i][k]) * 1000 - planner.arm.xy[j % 2]
                        guard abs(measured - Double(positions[i][j])) <= 0.02 else {
                            throw RuntimeError.invalid("reset mismatch")
                        }
                    }
                }
                arrays["xy_mm"] = MLXArray(positions)
            }
        } else {
            objective = .joints(goals: goals, tolerance: Float(task.tolerance))
            arrays["goal"] = MLXArray(goals)
        }
        let scores = try objective.score(task.kind == .joints ? states : samples, hold: task.hold)
        let rewards = scores.map(\.reward)
        let passed = scores.filter(\.success).count
        arrays["reward"] = MLXArray(rewards)
        arrays["success"] = MLXArray(scores.map { Float($0.success ? 1 : 0) })
        var label = "\(method) \(kind) · \(passed)/\(n) · reward \(rewards.reduce(0,+)/Float(n))"
        if usedShuffledRGB { label += " · Shuffled-RGB control" }
        var info = metadata
        if kind == "Demonstrate" {
            let name = "demo-" + UUID().uuidString
            info["manual"] = String(manual)
            if let recording {
                guard images.count == t else { throw RuntimeError.invalid("frame count") }
                try recording.finish()
                try FileManager.default.moveItem(at: recording.url, to: run.appendingPathComponent(name + ".mp4"))
                info["camera"] = camera
                arrays["rgb"] = MLXArray(images)
            }
            try checkpoint(arrays, file(name), info)
            label = "Episode saved · \(passed)/\(n)"
            if let adapter = Adapter() {
                do { _ = try adapter.call(["convert", file(name).path]) } catch {
                    label += " · LeRobot export failed: \(error)"
                }
            } else {
                label += " · LeRobot export needs Python"
            }
        } else {
            var name = method + (kind == "Train" ? "-train" : "-evaluation")
            if usedShuffledRGB { name += "-shuffled" }
            if method == "Trajectory" { name = "Trajectory-" + kind }
            if kind == "Train" {
                var update = Weights()
                switch method {
                case "Trajectory": update["commands"] = search.update(rewards)
                case "RL": update["gain"] = rl.update(rewards)
                case "PPO":
                    let stepRewards: [[Float]] = (0..<t).map { stepIdx in
                        (0..<n).map { w in
                            var err: Float = 0
                            for j in 0..<width { err += abs(states[stepIdx + 1][w][j] - goals[w][j]) }
                            let bonus: Float = (stepIdx == t - 1 && scores[w].success) ? 1.0 : 0.0
                            return -err / Float(width) + bonus
                        }
                    }
                    update = try ppo.update(stepRewards: stepRewards)
                case "Placement":
                    name = "placement-round-\(round)"
                    let value = placement.update(rewards, tail: samples.suffix(task.hold))
                    update["release_mm"] = value
                    arrays["release_mm"] = value
                    arrays["candidates_mm"] = MLXArray(bias)
                default:
                    let live = Demonstration(
                        states: states.dropLast().flatMap { $0 }, actions: actions.flatMap { $0 },
                        goals: Array(repeating: goals, count: t).flatMap { $0 }, images: [])
                    label = try fit(camera: nil, live: live, progress: progress).message ?? label
                }
                if last && !update.isEmpty { try checkpoint(update, destination(method), info) }
            }
            try checkpoint(arrays, file(name), info)
            if ProcessInfo.processInfo.environment["CUBIX_EXPORT_NPZ"] == "1", let adapter = Adapter() {
                _ = try adapter.call(["convert", file(name).path])
            }
        }
        var reply = try summary(label, success: passed)
        reply.meanReward = rewards.reduce(0, +) / Float(n)
        return reply
    }
}
