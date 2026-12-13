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
        var worst: Float = 0
        for i in 0..<q.shape[0] {
            let actual = try model.action(
                q[i].asArray(Float.self), goal: goals[i].asArray(Float.self),
                image: input["rgb"]?[i].asArray(Float.self) ?? [])
            let expected = y[i].asArray(Float.self)
            for j in actual.indices {
                guard actual[j].isFinite else { throw RuntimeError.invalid("nonfinite prediction") }
                worst = max(worst, abs(actual[j] - expected[j]))
            }
        }
        print(model.kind, q.shape, "maximum error", worst)
        guard worst < 1e-5 else { throw RuntimeError.invalid("policy parity") }
        return
    }
    guard args.count == 5, ["train", "evaluate"].contains(args[1]), let count = Int(args[4]) else {
        throw RuntimeError.invalid("train|evaluate SCENE NEW_CHECKPOINT.safetensors WORLDS")
    }
    let file = URL(fileURLWithPath: args[3])
    let spec = try JSONDecoder().decode(
        Spec.self, from: Data(contentsOf: URL(fileURLWithPath: "examples/so101.json")))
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
