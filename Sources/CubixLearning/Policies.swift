import Foundation
import MLX

typealias Weights = [String: MLXArray]

func checkpoint(_ weights: Weights, _ url: URL, _ metadata: [String: String]) throws {
    try saveToData(arrays: weights, metadata: metadata).write(to: url, options: .atomic)
}

struct Network {
    let parameters: [MLXArray]
    static let keys = ["layers.0.weight", "layers.2.weight", "layers.0.bias", "layers.2.bias"]

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let p = parameters
        let h = matmul(x, p[0].T)
        if p.count == 2 { return tanh(matmul(tanh(h), p[1].T)) }
        return matmul(tanh(h + p[2]), p[1].T) + p[3]
    }

    static func inputs(_ frames: MLXArray, _ q: MLXArray, _ center: MLXArray, _ scale: MLXArray) -> MLXArray {
        concatenated([clip((frames - center) / scale, min: -4, max: 4), q * 4], axis: 1)
    }
}

struct LearnedPolicy {
    let weights: Weights
    let camera: String?
    let cameras: [String]
    let net: Network
    let act: ACTRuntime?
    let visualACT: VisualACTRuntime?
    let width: Int
    let kind: String

    init(_ url: URL, kind: String, joints: Int, horizon: Int, identity: [String: String] = [:]) throws {
        let (w, metadata) = try loadArraysAndMetadata(url: url)
        // Legacy weights omit these fields. If present they must agree with the project.
        for (key, expected) in identity {
            if let actual = metadata[key], actual != expected {
                throw RuntimeError.invalid("checkpoint mismatch: " + key)
            }
        }
        self.kind = kind
        width = joints
        camera = metadata["camera"]
        weights = w
        if kind == "ACT" || kind == "ACTv2" {
            if metadata["architecture"] == "ACT-v2" || kind == "ACTv2" {
                let runtime = try VisualACTRuntime(weights: w, metadata: metadata, joints: joints)
                visualACT = runtime
                act = nil
                cameras = runtime.cameras
            } else {
                act = try ACTRuntime(weights: w, metadata: metadata, joints: joints)
                visualACT = nil
                cameras = camera.map { [$0] } ?? []
            }
            net = Network(parameters: [])
            return
        }
        act = nil
        visualACT = nil
        cameras = camera.map { [$0] } ?? []
        var shapes = [String: [Int]]()
        switch kind {
        case "RGB":
            guard metadata["camera"] != nil else { throw RuntimeError.invalid("missing camera") }
            shapes = [
                "center": [1728], "scale": [1728], "limits": [joints], "low": [joints], "high": [joints],
                Network.keys[0]: [64, 1728 + joints], Network.keys[1]: [joints, 64], Network.keys[2]: [64],
                Network.keys[3]: [joints],
            ]
        case "Imitation": shapes = [Network.keys[0]: [16, 1], Network.keys[1]: [1, 16]]
        case "RL": shapes = ["gain": [1]]
        case "PPO":
            shapes = [
                PPONetwork.actorKeys[0]: [PPONetwork.hidden, joints],
                PPONetwork.actorKeys[1]: [PPONetwork.hidden],
                PPONetwork.actorKeys[2]: [joints, PPONetwork.hidden],
                PPONetwork.actorKeys[3]: [joints],
                PPONetwork.actorKeys[4]: [joints],
                "scale": [1],
            ]
        case "Trajectory": shapes = ["commands": [horizon, joints]]
        case "Placement": shapes = ["release_mm": [1, 2]]
        default: throw RuntimeError.invalid(kind)
        }
        for (key, shape) in shapes {
            guard let a = w[key], a.shape == shape, a.dtype == .float32,
                a.asArray(Float.self).allSatisfy(\.isFinite)
            else { throw RuntimeError.invalid("invalid weights " + key) }
        }
        net = Network(parameters: Network.keys.compactMap { shapes[$0] == nil ? nil : w[$0] })
    }

    func reset() {
        act?.reset()
        visualACT?.reset()
    }

    func action(
        _ q: [Float],
        goal: [Float],
        image: [Float] = [],
        frames: [String: [UInt8]] = [:],
        scale: Float = 0.05
    ) throws -> [Float] {
        guard q.count == width, goal.count == width else { throw RuntimeError.invalid("joint input") }
        if let visualACT {
            return try visualACT.action(q, frames: frames)
        }
        if kind == "ACT", let act {
            return try act.action(q, image: image)
        }
        let x = MLXArray(q)
        let w = weights
        let output: MLXArray
        switch kind {
        case "RGB":
            guard image.count == 1728 else { throw RuntimeError.invalid("RGB feature count") }
            let input = Network.inputs(
                MLXArray(image, [1, 1728]), x.reshaped(1, width), w["center"]!, w["scale"]!)
            let delta = w["limits"]! * clip(net(input), min: -1, max: 1)
            output = clip(x + delta, min: w["low"]!, max: w["high"]!)
        case "RL": output = x + clip((MLXArray(goal) - x) * w["gain"]!, min: -scale, max: scale)
        case "PPO":
            let stepScale = w["scale"]?.asArray(Float.self).first ?? scale
            let obs = PPONetwork.encode(
                q: x.reshaped(1, width), goals: MLXArray(goal, [1, width]), scale: stepScale)
            let params = PPONetwork.actorKeys.map { w[$0]! }
            let meanDelta = PPONetwork.actorMean(obs, params: params).reshaped(width) * stepScale
            output = x + meanDelta
        case "Imitation":
            let error = (MLXArray(goal) - x) / scale
            output = x + scale * net(error.reshaped(width, 1)).reshaped(width)
        default: throw RuntimeError.invalid("not a feedback policy")
        }
        return output.asArray(Float.self)
    }
}

struct Demonstration {
    var states, actions, goals, images: Batch
}

enum Cloning {
    static func train(
        _ data: Demonstration, to url: URL, metadata: [String: String],
        seed: UInt64 = 42, progress: (Int) throws -> Void
    ) throws -> Float {
        guard let width = data.states.first?.count, width > 0, !data.states.isEmpty,
            data.actions.count == data.states.count, data.goals.count == data.states.count,
            [data.actions, data.states, data.goals].allSatisfy({
                $0.allSatisfy { $0.count == width && $0.allSatisfy(\.isFinite) }
            })
        else { throw RuntimeError.invalid("unaligned episode") }
        MLXRandom.seed(seed)
        let visual = metadata["camera"] != nil
        let q = MLXArray(data.states)
        let actions = MLXArray(data.actions)
        let x: MLXArray
        let y: MLXArray
        var weights = Weights()
        if visual {
            guard data.images.count == data.states.count, data.images.allSatisfy({ $0.count == 1728 }) else {
                throw RuntimeError.invalid("unaligned RGB")
            }
            let frames = MLXArray(data.images)
            guard MLX.max(MLX.max(frames, axis: 0) - MLX.min(frames, axis: 0)).item(Float.self) >= 0.002 else {
                throw RuntimeError.invalid("static camera")
            }
            let center = mean(frames, axis: 0)
            let scale = maximum(MLX.std(frames, axis: 0), 0.02)
            x = Network.inputs(frames, q, center, scale)
            let limits = maximum(MLX.max(MLX.abs(actions - q), axis: 0), 1e-5)
            y = (actions - q) / limits
            weights = [
                "center": center, "scale": scale, "limits": limits,
                "low": MLX.min(actions, axis: 0), "high": MLX.max(actions, axis: 0),
            ]
        } else {
            x = ((MLXArray(data.goals) - q) / 0.05).reshaped(-1, 1)
            y = ((actions - q) / 0.05).reshaped(-1, 1)
            guard MLX.max(MLX.abs(x)).item(Float.self) > 0.00002 else {
                throw RuntimeError.invalid("stationary goal")
            }
        }
        let hidden = visual ? 64 : 16
        let output = visual ? width : 1
        func random(_ shape: [Int], input: Int) -> MLXArray {
            let bound = 1 / sqrt(Float(input))
            return MLXRandom.uniform(-bound..<bound, shape)
        }
        var p = [random([hidden, x.shape[1]], input: x.shape[1])]
        if visual {
            let bias = random([hidden], input: x.shape[1])
            p += [random([output, hidden], input: hidden), bias, random([output], input: hidden)]
        } else {
            p.append(random([1, hidden], input: hidden))
        }
        let count = p.count
        var m = p.map { MLXArray.zeros($0.shape) }
        var v = m
        let gradient = valueAndGrad(
            { args in
                let pred = Network(parameters: Array(args.prefix(count)))(args[count])
                return [mean(square(pred - args[count + 1]))]
            }, argumentNumbers: 0..<count)
        func error() -> Float {
            var delta = Network(parameters: p)(x) - y
            if let limits = weights["limits"] { delta = delta * limits }
            return mean(square(delta)).item(Float.self)
        }
        let initial = error()
        let rate: Float = visual ? 0.001 : 0.01
        for step in 1...300 {
            try progress(step)
            let ids = MLXRandom.randInt(0..<x.shape[0], [visual ? min(128, x.shape[0]) : 1024])
            let (_, g) = gradient(p + [x[ids], y[ids]])
            // MLX Adam defaults (bias correction disabled).
            for i in p.indices {
                m[i] = 0.9 * m[i] + 0.1 * g[i]
                v[i] = 0.999 * v[i] + 0.001 * square(g[i])
                p[i] = p[i] - rate * m[i] / (sqrt(v[i]) + 1e-8)
            }
            eval(p + m + v)
        }
        let final = error()
        guard final.isFinite && final < initial else {
            throw RuntimeError.invalid("training failed to reduce loss")
        }
        for i in p.indices { weights[Network.keys[i]] = p[i] }
        try progress(300)
        try checkpoint(
            weights, url,
            metadata.merging(["seed": String(seed), "initial_mse": String(initial), "mse": String(final)]) {
                a, _ in a
            })
        return final
    }
}
