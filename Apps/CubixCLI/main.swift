import Foundation
import MLX

struct Spec: Decodable {
    let joints: [String]
    let low, high: [Float]
    let tolerance_rad, max_delta_rad: Float
    let horizon, hold_frames: Int
}

func run() throws {
    let args = CommandLine.arguments
    if args.count == 4, args[1] == "compare" {
        let path = URL(fileURLWithPath: args[2])
        let input = try loadArrays(url: URL(fileURLWithPath: args[3]))
        guard let q = input["q"], let y = input["action"], let goals = input["goal"] else {
            throw RuntimeError.invalid("comparison data")
        }
        let model = try LearnedPolicy(
            path, kind: path.deletingPathExtension().lastPathComponent,
            joints: q.shape[1], horizon: q.shape[0])
        let benchmark = ProcessInfo.processInfo.environment["CUBIX_BENCH"] == "1"
        var rows = [([Float], [Float], [Float], [Float])]()
        var worst: Float = 0
        for i in 0..<q.shape[0] {
            let state = q[i].asArray(Float.self)
            let goal = goals[i].asArray(Float.self)
            let frame = input["rgb"]?[i].asArray(Float.self) ?? []
            let actual = try model.action(state, goal: goal, image: frame)
            let expected = y[i].asArray(Float.self)
            if benchmark { rows.append((state, goal, frame, expected)) }
            for j in actual.indices {
                guard actual[j].isFinite else { throw RuntimeError.invalid("nonfinite prediction") }
                worst = max(worst, abs(actual[j] - expected[j]))
            }
        }
        print(model.kind, q.shape, "maximum error", worst)
        guard worst < 1e-5 else { throw RuntimeError.invalid("policy parity") }
        if benchmark {
            for device in [Device.gpu, Device.cpu] {
                try Device.withDefaultDevice(device) {
                    var timings = [Double]()
                    var error: Float = 0
                    for (i, pair) in rows.enumerated() {
                        let (state, goal, image, expected) = pair
                        let start = ProcessInfo.processInfo.systemUptime
                        let actual = try model.action(state, goal: goal, image: image)
                        let elapsed = ProcessInfo.processInfo.systemUptime - start
                        if i >= 5 { timings.append(elapsed * 1000) }
                        for j in actual.indices {
                            guard actual[j].isFinite else { throw RuntimeError.invalid("nonfinite prediction") }
                            error = max(error, abs(expected[j] - actual[j]))
                        }
                    }
                    guard !timings.isEmpty, error < 1e-5 else { throw RuntimeError.invalid("device parity") }
                    timings.sort()
                    print(model.kind, device, "policy p50/p95 ms", timings[(timings.count-1)/2],
                          timings[Int(ceil(0.95 * Double(timings.count))) - 1], "max error", error)
                }
            }
        }
        return
    }
    if args.count >= 5, args[1] == "train-ppo", let count = Int(args[4]) {
        let rounds = args.count >= 6 ? (Int(args[5]) ?? 6) : 6
        let file = URL(fileURLWithPath: args[3])
        guard !FileManager.default.fileExists(atPath: file.path) else {
            throw RuntimeError.invalid("choose a new output")
        }
        guard let executable = Bundle.main.executableURL else { throw RuntimeError.invalid("CLI path") }
        let specURL = executable.resolvingSymlinksInPath().deletingLastPathComponent().appendingPathComponent("so101.json")
        let spec = try JSONDecoder().decode(Spec.self, from: Data(contentsOf: specURL))
        let env = try SteelEnvironment(scene: URL(fileURLWithPath: args[2]), joints: spec.joints, worlds: count)
        let goals: Batch = (0..<count).map { i in
            let fraction = Float(i + 1) / Float(count + 1)
            return spec.low.indices.map { j in spec.low[j] + fraction * (spec.high[j] - spec.low[j]) }
        }
        let trainer = PPOTrainer()
        var weights = Weights()
        var lastPassed = 0
        for round in 1...rounds {
            try trainer.start(joints: spec.joints.count, round: round, scale: spec.max_delta_rad)
            var q = try env.reset()
            var states = [q]
            var stepRewards = [[Float]]()
            for t in 0..<spec.horizon {
                let raw = try trainer.act(q, goals: goals)
                let bounded = raw.map { row in
                    row.indices.map { j in min(env.limits[j].upperBound, max(env.limits[j].lowerBound, row[j])) }
                }
                q = try env.step(bounded)
                states.append(q)
                stepRewards.append((0..<count).map { w in
                    var err: Float = 0
                    for j in spec.joints.indices { err += abs(q[w][j] - goals[w][j]) }
                    return -err / Float(spec.joints.count) + (t == spec.horizon - 1 && err / Float(spec.joints.count) <= spec.tolerance_rad ? 1 : 0)
                })
            }
            let scores = try Objective.joints(goals: goals, tolerance: spec.tolerance_rad).score(states, hold: spec.hold_frames)
            lastPassed = scores.filter(\.success).count
            weights = try trainer.update(stepRewards: stepRewards)
        }
        try checkpoint(
            weights, file,
            ["architecture": "PPO-v1", "joints": spec.joints.joined(separator: ","), "rounds": String(rounds)])
        print("PPO trained", lastPassed, "of", count, "held after", rounds, "rounds")
        return
    }
    if args.count >= 4, args[1] == "train-act" {
        let demosDir = URL(fileURLWithPath: args[2])
        let output = URL(fileURLWithPath: args[3])
        let chunkSize = args.count >= 5 ? (Int(args[4]) ?? 8) : 8
        guard !FileManager.default.fileExists(atPath: output.path) else {
            throw RuntimeError.invalid("choose a new output")
        }
        let files = try FileManager.default.contentsOfDirectory(at: demosDir, includingPropertiesForKeys: nil)
            .filter { $0.lastPathComponent.hasPrefix("demo-") && $0.pathExtension == "safetensors" }
            .sorted { $0.path < $1.path }
        var episodes = [Demonstration]()
        var camera: String?
        var jointsHeader = ""
        for file in files {
            let (w, meta) = try loadArraysAndMetadata(url: file)
            guard w["success"]?.asArray(Float.self) == [1], let q = w["q"], let a = w["action"], q.ndim == 3, a.ndim == 3 else {
                continue
            }
            let width = q.shape[2]
            if jointsHeader.isEmpty { jointsHeader = meta["joints"] ?? "" }
            if camera == nil { camera = meta["camera"] }
            let images = w["rgb"]?.rows(width: 1728) ?? []
            episodes.append(
                Demonstration(
                    states: Array(q.rows(width: width).dropLast()), actions: a.rows(width: width),
                    goals: [], images: images))
        }
        guard !episodes.isEmpty else { throw RuntimeError.invalid("no successful demo-*.safetensors found") }
        var meta = ["joints": jointsHeader]
        if let camera, episodes.allSatisfy({ $0.images.count == $0.states.count }) { meta["camera"] = camera }
        let mse = try ACTTrainer.train(episodes, to: output, metadata: meta, chunkSize: chunkSize) { _ in }
        print("ACT trained on", episodes.count, "episodes · chunk", chunkSize, "· MSE", mse)
        return
    }
    if args.count == 6, args[1] == "evaluate-policy", let count = Int(args[5]) {
        let sceneURL = URL(fileURLWithPath: args[2])
        let ckpt = URL(fileURLWithPath: args[3])
        let method = args[4]
        guard let executable = Bundle.main.executableURL else { throw RuntimeError.invalid("CLI path") }
        let specURL = executable.resolvingSymlinksInPath().deletingLastPathComponent().appendingPathComponent("so101.json")
        let spec = try JSONDecoder().decode(Spec.self, from: Data(contentsOf: specURL))
        let env = try SteelEnvironment(scene: sceneURL, joints: spec.joints, worlds: count)
        let policy = try LearnedPolicy(ckpt, kind: method, joints: spec.joints.count, horizon: spec.horizon)
        policy.reset()
        let goals: Batch = (0..<count).map { i in
            let fraction = Float(i + 1) / Float(count + 1)
            return spec.low.indices.map { j in spec.low[j] + fraction * (spec.high[j] - spec.low[j]) }
        }
        var q = try env.reset()
        var states = [q]
        for _ in 0..<spec.horizon {
            let actions = try q.indices.map { w -> [Float] in
                let raw = try policy.action(q[w], goal: goals[w], scale: spec.max_delta_rad)
                return raw.indices.map { j in min(env.limits[j].upperBound, max(env.limits[j].lowerBound, raw[j])) }
            }
            q = try env.step(actions)
            states.append(q)
        }
        let scores = try Objective.joints(goals: goals, tolerance: spec.tolerance_rad).score(states, hold: spec.hold_frames)
        print(method, scores.filter(\.success).count, "of", count, "held")
        return
    }
    guard args.count == 5, ["train", "evaluate"].contains(args[1]), let count = Int(args[4]) else {
        throw RuntimeError.invalid("train|evaluate|train-ppo|train-act|evaluate-policy ...")
    }
    let file = URL(fileURLWithPath: args[3])
    guard let executable = Bundle.main.executableURL else { throw RuntimeError.invalid("CLI path") }
    let specURL = executable.resolvingSymlinksInPath().deletingLastPathComponent().appendingPathComponent("so101.json")
    let spec = try JSONDecoder().decode(Spec.self, from: Data(contentsOf: specURL))
    let env = try SteelEnvironment(scene: URL(fileURLWithPath: args[2]), joints: spec.joints, worlds: count)
    let training = args[1] == "train"
    if training && FileManager.default.fileExists(atPath: file.path) {
        throw RuntimeError.invalid("choose a new output")
    }
    let policy =
        training
        ? nil : try LearnedPolicy(file, kind: "Imitation", joints: spec.joints.count, horizon: spec.horizon)
    let expert = Feedback(gain: 0.25, limit: spec.max_delta_rad)
    let goals: Batch = (0..<count).map { i in
        let fraction = Float(i + 1) / Float(count + 1)
        return spec.low.indices.map { j in spec.low[j] + fraction * (spec.high[j] - spec.low[j]) }
    }
    var data = Demonstration(states: [], actions: [], goals: [], images: [])
    var q = try env.reset()
    var states = [q]
    let start = ProcessInfo.processInfo.systemUptime
    for _ in 0..<spec.horizon {
        let actions: Batch
        if let policy {
            actions = try q.indices.map { try policy.action(q[$0], goal: goals[$0], scale: spec.max_delta_rad) }
        } else {
            actions = try expert.commands(q, goals: goals)
        }
        data.states += q
        data.actions += actions
        data.goals += goals
        q = try env.step(actions)
        states.append(q)
    }
    let elapsed = ProcessInfo.processInfo.systemUptime - start
    let scores = try Objective.joints(goals: goals, tolerance: spec.tolerance_rad).score(
        states, hold: spec.hold_frames)
    print(
        Device.defaultDevice(), scores.filter(\.success).count, "of", count, "held",
        Double(count * spec.horizon) / elapsed, "world frames/s")
    if training {
        let t = ProcessInfo.processInfo.systemUptime
        let loss = try Cloning.train(
            data, to: file, metadata: ["architecture": "joint-v1", "joints": spec.joints.joined(separator: ",")]
        ) { _ in }
        print("MSE", loss, 300 / (ProcessInfo.processInfo.systemUptime - t), "updates/s")
    }
}
do { try run() } catch {
    print(error)
    exit(1)
}
