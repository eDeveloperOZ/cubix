import Foundation
import MLX

/// Residual MLP encoder + temporal action-chunk decoder for ACT-style imitation in MLX Swift.
/// Predicts `chunkSize` relative joint deltas simultaneously and executes via `ActionChunkBuffer`.
struct ACTNetwork {
    let parameters: [MLXArray]
    static let keys = [
        "enc.0.weight", "enc.0.bias",
        "enc.1.weight", "enc.1.bias",
        "head.weight", "head.bias",
    ]
    static let hidden = 128

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let p = parameters
        let h0 = MLX.tanh(matmul(x, p[0].T) + p[1])
        let h1 = MLX.tanh(matmul(h0, p[2].T) + p[3]) + h0 * 0.5
        return MLX.tanh(matmul(h1, p[4].T) + p[5])
    }

    static func encode(
        frames: MLXArray?,
        q: MLXArray,
        qCenter: MLXArray,
        qScale: MLXArray,
        rgbCenter: MLXArray?,
        rgbScale: MLXArray?
    ) -> MLXArray {
        let qNorm = MLX.clip((q - qCenter) / qScale, min: -4, max: 4)
        if let frames, let rgbCenter, let rgbScale {
            let visual = MLX.clip((frames - rgbCenter) / rgbScale, min: -4, max: 4)
            return concatenated([visual, qNorm * 2], axis: 1)
        }
        return qNorm
    }
}

/// Stateful runtime wrapper pairing an MLX Swift ACT checkpoint with `ActionChunkBuffer`.
final class ACTRuntime {
    let weights: Weights
    let net: ACTNetwork
    let joints: Int
    let chunkSize: Int
    let visual: Bool
    private var buffer: ActionChunkBuffer

    init(weights: Weights, metadata: [String: String], joints: Int) throws {
        guard let rawChunk = metadata["chunk_size"], let chunkSize = Int(rawChunk), chunkSize >= 1, chunkSize <= 64 else {
            throw RuntimeError.invalid("ACT chunk_size metadata")
        }
        let decay = metadata["ensemble_decay"].flatMap(Double.init) ?? 0.01
        let visual = metadata["camera"] != nil
        let inDim = (visual ? 1728 : 0) + joints
        let outDim = chunkSize * joints
        var expected: [String: [Int]] = [
            "q_center": [joints], "q_scale": [joints],
            "limits": [joints], "low": [joints], "high": [joints],
            ACTNetwork.keys[0]: [ACTNetwork.hidden, inDim],
            ACTNetwork.keys[1]: [ACTNetwork.hidden],
            ACTNetwork.keys[2]: [ACTNetwork.hidden, ACTNetwork.hidden],
            ACTNetwork.keys[3]: [ACTNetwork.hidden],
            ACTNetwork.keys[4]: [outDim, ACTNetwork.hidden],
            ACTNetwork.keys[5]: [outDim],
        ]
        if visual {
            expected["rgb_center"] = [1728]
            expected["rgb_scale"] = [1728]
        }
        for (key, shape) in expected {
            guard let array = weights[key], array.shape == shape, array.dtype == .float32,
                array.asArray(Float.self).allSatisfy(\.isFinite)
            else { throw RuntimeError.invalid("invalid ACT weights " + key) }
        }
        let low = weights["low"]!.asArray(Float.self)
        let high = weights["high"]!.asArray(Float.self)
        let bounds = zip(low, high).map { $0...$1 }
        self.weights = weights
        self.net = ACTNetwork(parameters: ACTNetwork.keys.map { weights[$0]! })
        self.joints = joints
        self.chunkSize = chunkSize
        self.visual = visual
        self.buffer = try ActionChunkBuffer(joints: joints, chunkSize: chunkSize, ensembleDecay: decay, bounds: bounds)
    }

    func reset() {
        buffer.reset()
    }

    func action(_ q: [Float], image: [Float]) throws -> [Float] {
        guard q.count == joints, q.allSatisfy(\.isFinite) else { throw RuntimeError.invalid("ACT joint input") }
        let frames: MLXArray?
        if visual {
            guard image.count == 1728, image.allSatisfy(\.isFinite) else {
                throw RuntimeError.invalid("ACT RGB feature count")
            }
            frames = MLXArray(image, [1, 1728])
        } else {
            frames = nil
        }
        let x = ACTNetwork.encode(
            frames: frames,
            q: MLXArray(q, [1, joints]),
            qCenter: weights["q_center"]!,
            qScale: weights["q_scale"]!,
            rgbCenter: weights["rgb_center"],
            rgbScale: weights["rgb_scale"]
        )
        let pred = net(x).reshaped(chunkSize, joints)
        let deltas = pred * weights["limits"]!.reshaped(1, joints)
        let absolute = MLX.clip(
            MLXArray(q, [1, joints]) + deltas,
            min: weights["low"]!.reshaped(1, joints),
            max: weights["high"]!.reshaped(1, joints)
        )
        let chunk = absolute.rows(width: joints)
        return try buffer.step(with: chunk)
    }
}

enum ACTTrainer {
    struct TrainingWindows {
        var states: Batch
        var images: Batch
        var chunks: Batch  // [N, chunkSize * joints] relative deltas from states[i]
    }

    /// Build chunked supervised windows while respecting episode boundaries.
    static func windows(from episodes: [Demonstration], chunkSize: Int, visual: Bool) throws -> TrainingWindows {
        guard chunkSize >= 1, chunkSize <= 64, !episodes.isEmpty else {
            throw RuntimeError.invalid("ACT episodes or chunk size")
        }
        var states = Batch()
        var images = Batch()
        var chunks = Batch()

        for episode in episodes {
            let t = episode.states.count
            guard t > 0, episode.actions.count == t,
                let width = episode.states.first?.count, width > 0,
                !visual || episode.images.count == t
            else { throw RuntimeError.invalid("unaligned ACT episode") }
            for i in 0..<t {
                let q = episode.states[i]
                guard q.count == width, q.allSatisfy(\.isFinite) else {
                    throw RuntimeError.invalid("nonfinite ACT state")
                }
                var flat = [Float]()
                flat.reserveCapacity(chunkSize * width)
                for offset in 0..<chunkSize {
                    let target = episode.actions[min(i + offset, t - 1)]
                    guard target.count == width, target.allSatisfy(\.isFinite) else {
                        throw RuntimeError.invalid("nonfinite ACT action")
                    }
                    for j in 0..<width { flat.append(target[j] - q[j]) }
                }
                states.append(q)
                if visual {
                    let frame = episode.images[i]
                    guard frame.count == 1728, frame.allSatisfy(\.isFinite) else {
                        throw RuntimeError.invalid("unaligned ACT RGB")
                    }
                    images.append(frame)
                }
                chunks.append(flat)
            }
        }
        return TrainingWindows(states: states, images: images, chunks: chunks)
    }

    static func train(
        _ episodes: [Demonstration],
        to url: URL,
        metadata: [String: String],
        chunkSize: Int = 8,
        ensembleDecay: Double = 0.01,
        seed: UInt64 = 42,
        steps: Int = 300,
        progress: (Int) throws -> Void
    ) throws -> Float {
        let visual = metadata["camera"] != nil
        let dataset = try windows(from: episodes, chunkSize: chunkSize, visual: visual)
        guard let width = dataset.states.first?.count, !dataset.states.isEmpty else {
            throw RuntimeError.invalid("empty ACT dataset")
        }
        MLXRandom.seed(seed)

        let q = MLXArray(dataset.states)
        let qCenter = MLX.mean(q, axis: 0)
        let qScale = MLX.maximum(MLX.std(q, axis: 0), 0.05)

        var weights = Weights()
        weights["q_center"] = qCenter
        weights["q_scale"] = qScale

        let frames: MLXArray?
        if visual {
            let f = MLXArray(dataset.images)
            guard MLX.max(MLX.max(f, axis: 0) - MLX.min(f, axis: 0)).item(Float.self) >= 0.002 else {
                throw RuntimeError.invalid("static camera")
            }
            let rgbCenter = MLX.mean(f, axis: 0)
            let rgbScale = MLX.maximum(MLX.std(f, axis: 0), 0.02)
            weights["rgb_center"] = rgbCenter
            weights["rgb_scale"] = rgbScale
            frames = f
        } else {
            frames = nil
        }

        let rawChunks = MLXArray(dataset.chunks).reshaped(-1, chunkSize, width)
        let limits = MLX.maximum(MLX.max(MLX.max(MLX.abs(rawChunks), axis: 0), axis: 0), 1e-4)
        let y = (rawChunks / limits.reshaped(1, 1, width)).reshaped(-1, chunkSize * width)

        let allActions = MLXArray(episodes.flatMap(\.actions))
        weights["limits"] = limits
        weights["low"] = MLX.min(allActions, axis: 0)
        weights["high"] = MLX.max(allActions, axis: 0)

        let x = ACTNetwork.encode(
            frames: frames,
            q: q,
            qCenter: qCenter,
            qScale: qScale,
            rgbCenter: weights["rgb_center"],
            rgbScale: weights["rgb_scale"]
        )

        let inDim = x.shape[1]
        let outDim = chunkSize * width
        let hidden = ACTNetwork.hidden
        func random(_ shape: [Int], fanIn: Int) -> MLXArray {
            let bound = 1 / Float(Swift.max(1, fanIn)).squareRoot()
            return MLXRandom.uniform(-bound..<bound, shape)
        }
        var p = [
            random([hidden, inDim], fanIn: inDim),
            MLXArray.zeros([hidden]),
            random([hidden, hidden], fanIn: hidden),
            MLXArray.zeros([hidden]),
            random([outDim, hidden], fanIn: hidden),
            MLXArray.zeros([outDim]),
        ]
        let count = p.count
        var m = p.map { MLXArray.zeros($0.shape) }
        var v = m

        let gradient = valueAndGrad(
            { args in
                let pred = ACTNetwork(parameters: Array(args.prefix(count)))(args[count])
                let target = args[count + 1]
                let diff = pred - target
                // Smooth Huber-like L1 + MSE reconstruction plus temporal smoothness.
                let mse = MLX.mean(MLX.square(diff))
                let l1 = MLX.mean(MLX.abs(diff))
                var total = 0.5 * mse + 0.5 * l1
                if chunkSize > 1 {
                    let seq = pred.reshaped(-1, chunkSize, width)
                    let smooth = MLX.mean(MLX.square(seq[0..., 1..<chunkSize, 0...] - seq[0..., 0..<(chunkSize - 1), 0...]))
                    total = total + 0.05 * smooth
                }
                return [total]
            }, argumentNumbers: 0..<count)

        func measureLoss() -> Float {
            let pred = ACTNetwork(parameters: p)(x)
            let scaled = (pred.reshaped(-1, chunkSize, width) - y.reshaped(-1, chunkSize, width))
                * limits.reshaped(1, 1, width)
            return MLX.mean(MLX.square(scaled)).item(Float.self)
        }

        let initial = measureLoss()
        let batch = Swift.min(128, x.shape[0])
        let rate: Float = 0.001
        for step in 1...steps {
            try progress(step)
            let ids = MLXRandom.randInt(0..<x.shape[0], [batch])
            let (_, g) = gradient(p + [x[ids], y[ids]])
            for i in p.indices {
                m[i] = 0.9 * m[i] + 0.1 * g[i]
                v[i] = 0.999 * v[i] + 0.001 * MLX.square(g[i])
                p[i] = p[i] - rate * m[i] / (MLX.sqrt(v[i]) + 1e-8)
            }
            eval(p + m + v)
        }

        let final = measureLoss()
        guard final.isFinite && final < initial else {
            throw RuntimeError.invalid("ACT training failed to reduce loss")
        }
        for i in p.indices { weights[ACTNetwork.keys[i]] = p[i] }
        try progress(steps)
        var outMeta = metadata
        outMeta["architecture"] = "ACT-v1"
        outMeta["chunk_size"] = String(chunkSize)
        outMeta["ensemble_decay"] = String(ensembleDecay)
        outMeta["visual"] = visual ? "true" : "false"
        outMeta["seed"] = String(seed)
        outMeta["initial_mse"] = String(initial)
        outMeta["mse"] = String(final)
        try checkpoint(weights, url, outMeta)
        return final
    }
}
