import CryptoKit
import Foundation
import MLX
import SteelViewer

private struct GridTrial: Decodable {
    let x, y, repeatID: Int
    let mode: String

    var name: String { "\(mode)_\(x)_\(y)_\(repeatID)" }
    var anchor: Bool { mode == "live" && y == -46 && (x == 215 || x == 209) }
}

extension Workspace {
    // Invoked only through the disposable workspace check in tests/act-grid.sh.
    func runFrozenGrid() throws {
        let trials = try JSONDecoder().decode(
            [GridTrial].self, from: Data(contentsOf: base.appendingPathComponent("plan.json")))
        let expected = try String(contentsOf: base.appendingPathComponent("weights.sha256"), encoding: .utf8)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        func verify(_ file: URL) throws {
            let hash = SHA256.hash(data: try Data(contentsOf: file)).map { String(format: "%02x", $0) }.joined()
            guard hash == expected else { throw RuntimeError.invalid("ACT weights changed") }
        }

        try load(base.appendingPathComponent("Transfer"))
        try switchMode("Evaluate")
        guard let model = records.first(where: { $0.method == "ACT" }) else {
            throw RuntimeError.invalid("Missing ACT model")
        }
        try verify(model.weight)
        try inspect(model)
        let w = world
        guard let exp = w.experiment, let cube = w.cubes.first, w.task.horizon == 248,
            let wrist = w.task.observation, w.task.placement?.object == cube.id
        else { throw RuntimeError.invalid("Expected the wrist placement fixture") }
        let checkpointURL = exp.run.appendingPathComponent("ACT.safetensors")
        try verify(checkpointURL)
        let original = w.scene
        let (demo, info) = try loadArraysAndMetadata(url: base.appendingPathComponent("demo.safetensors"))
        guard info["camera"] == wrist, let q = demo["q"], q.shape == [249, 1, 6],
            let rgb = demo["rgb"], rgb.shape == [248, 1728],
            let action = demo["action"], action.shape == [248, 1, 6]
        else { throw RuntimeError.invalid("Incompatible demonstration") }
        let states = q.rows(width: 6), images = rgb.rows(width: 1728), expert = action.rows(width: 6)
        // Teacher forcing supplies both recorded joints and images to the frozen policy.
        let trained = try exp.load("ACT")
        trained.reset()
        let teacher = try images.indices.map {
            try trained.action(states[$0], goal: w.task.target.map(Float.init), image: images[$0])
        }
        var actions = [Int: Batch]()
        for (index, trial) in trials.enumerated() {
            try autoreleasepool {
                try verify(checkpointURL)
                var layout = original
                let point = SIMD3(Double(trial.x) / 1000, Double(trial.y) / 1000, cube.position.z)
                guard layout.configure(cube.id, position: point, rotation: cube.rotationDegrees,
                                       fixed: cube.fixedBase, size: cube.boxSize)
                else { throw RuntimeError.invalid("Invalid position") }
                w.scene = try original.applyingStartPoses(from: layout)
                w.shuffledRGBControl = false
                w.varyEvaluation = false
                let commands: Batch?
                switch trial.mode {
                case "live", "demoRGB": commands = nil
                case "expert": commands = expert
                case "teacher": commands = teacher
                case "open215", "open209":
                    guard let tape = actions[trial.mode == "open215" ? 215 : 209] else {
                        throw RuntimeError.invalid("Missing live anchor trajectory")
                    }
                    commands = tape
                default: throw RuntimeError.invalid("Unknown grid control")
                }
                try w.run("Evaluate", timed: false)
                guard w.visualRun, w.selected == "ACT", w.feed == wrist, w.experiment === exp,
                    !exp.usedShuffledRGB, w.step == 0, w.session != nil
                else { throw RuntimeError.invalid("Incorrect ACT rollout") }
                var inputs = Batch()
                while w.running {
                    try autoreleasepool {
                        let replay = trial.mode == "demoRGB" ? World.ReplayInput.image(images[w.step])
                            : commands.map { .action($0[w.step]) }
                        try w.tick(replay: replay)
                        if trial.anchor { inputs.append(exp.image) }
                    }
                }
                let dest = base.appendingPathComponent(trial.name + ".safetensors")
                try FileManager.default.copyItem(
                    at: exp.run.appendingPathComponent("ACT-evaluation.safetensors"), to: dest)
                let (result, _) = try loadArraysAndMetadata(url: dest)
                guard w.step == 248, let samples = result["samples"], samples.shape == [249, 1, 9],
                    let tape = result["action"], tape.shape == [248, 1, 6]
                else { throw RuntimeError.invalid("Incomplete trial") }
                let start = samples.rows(width: 9)[0]
                guard abs(start[0] * 1000 - Float(trial.x)) < 0.001, abs(start[1] * 1000 - Float(trial.y)) < 0.001
                else { throw RuntimeError.invalid("Incorrect reset") }
                if trial.anchor {
                    try checkpoint(["rgb": MLXArray(inputs)], base.appendingPathComponent(trial.name + ".inputs"),
                                   ["camera": wrist])
                    if trial.repeatID == 1 { actions[trial.x] = tape.rows(width: 6) }
                }
                print(index + 1, trials.count, trial.name, w.status)
                fflush(stdout)
            }
        }
        try verify(checkpointURL)
        try verify(model.weight)
        print("Frozen ACT verified", expected)
    }
}
