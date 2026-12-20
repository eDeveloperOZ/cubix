import Foundation
import MLX

/// One multi-camera demonstration episode with compact `UInt8` RGB frames (`[T, 45, 80, 3]`).
struct VisualDemonstration {
    var states: Batch
    var actions: Batch
    var frames: [String: MLXArray]
}

/// Deterministic shuffled-frame negative control for multi-camera `UInt8` (`45x80x3`) policies.
/// Uses the same `ResetStream` Fisher-Yates permutation contract as `ShuffledFrameControl`.
struct ShuffledMultiFrameControl {
    let seed: UInt32
    let cameras: [String]
    private let order: [Int]
    private let banks: [String: [[UInt8]]]

    init(banks: [String: [[UInt8]]], cameras: [String], seed: UInt32 = 42) throws {
        guard !cameras.isEmpty, Set(cameras).count == cameras.count else {
            throw RuntimeError.invalid("shuffled multi-camera control requires at least one camera")
        }
        var total = -1
        for cam in cameras {
            guard let frames = banks[cam], frames.count >= 2,
                frames.allSatisfy({ $0.count == RGBFrame.byteCount })
            else {
                throw RuntimeError.invalid("invalid shuffled frame bank for camera " + cam)
            }
            if total == -1 {
                total = frames.count
            } else if frames.count != total {
                throw RuntimeError.invalid("unaligned camera frame banks for shuffled control")
            }
        }
        var perm = Array(0..<total)
        var rng = ResetStream(seed: seed, round: 0)
        for i in stride(from: perm.count - 1, through: 1, by: -1) {
            let j = Swift.min(i, Int(rng.uniform() * Double(i + 1)))
            perm.swapAt(i, j)
        }
        if perm == Array(0..<total) {
            perm.append(perm.removeFirst())
        }
        self.seed = seed
        self.cameras = cameras
        self.order = perm
        self.banks = banks
    }

    func frames(at step: Int) -> [String: [UInt8]] {
        let index = order[abs(step) % order.count]
        var result = [String: [UInt8]](minimumCapacity: cameras.count)
        for cam in cameras {
            result[cam] = banks[cam]![index]
        }
        return result
    }
}

/// Spatial Softmax 2D CNN encoder + multi-camera proprioceptive fusion + action-chunk decoder (`ACT-v2`).
///
/// Each configured camera passes `[B, 45, 80, 3]` normalized to `[-1, 1]` through 3 NHWC Conv2D layers:
///   - `conv0`: `[16, 5, 5, 3]`, stride 2, pad 2 + ReLU -> `[B, 23, 40, 16]`
///   - `conv1`: `[24, 3, 3, 16]`, stride 2, pad 1 + ReLU -> `[B, 12, 20, 24]`
///   - `conv2`: `[32, 3, 3, 24]`, stride 1, pad 1        -> `[B, 12, 20, 32]`
///   - Spatial Softmax over the `12 x 20 = 240` spatial grid -> `[B, 64]` expected `(x, y)` coordinates.
/// Visual keypoints are concatenated with normalized `[q, q_vel]` and decoded by a 3-layer residual MLP
/// into `chunkSize` relative joint deltas.
struct VisualACTNetwork {
    static let frameHeight = RGBFrame.height  // 45
    static let frameWidth = RGBFrame.width    // 80
    static let spatialH = 12
    static let spatialW = 20
    static let spatialCells = spatialH * spatialW  // 240
    static let spatialChannels = 32
    static let visualDimPerCamera = spatialChannels * 2  // 64
    static let hidden = 192
    static let paramsPerCamera = 6

    static let decoderKeys = [
        "dec.0.weight", "dec.0.bias",
        "dec.1.weight", "dec.1.bias",
        "head.weight", "head.bias",
    ]

    static func cameraKeys(for camera: String) -> [String] {
        [
            "cam.\(camera).conv0.weight", "cam.\(camera).conv0.bias",
            "cam.\(camera).conv1.weight", "cam.\(camera).conv1.bias",
            "cam.\(camera).conv2.weight", "cam.\(camera).conv2.bias",
        ]
    }

    static func parameterKeys(cameras: [String]) -> [String] {
        cameras.flatMap { cameraKeys(for: $0) } + decoderKeys
    }

    /// Fixed normalized `[-1, 1]` coordinate grids `(posX, posY)` of shape `[1, 240, 1]`.
    static func coordinateGrids() -> (MLXArray, MLXArray) {
        var xs = [Float]()
        var ys = [Float]()
        xs.reserveCapacity(spatialCells)
        ys.reserveCapacity(spatialCells)
        for r in 0..<spatialH {
            let y = Float(r) / Float(spatialH - 1) * 2.0 - 1.0
            for c in 0..<spatialW {
                let x = Float(c) / Float(spatialW - 1) * 2.0 - 1.0
                xs.append(x)
                ys.append(y)
            }
        }
        return (MLXArray(xs, [1, spatialCells, 1]), MLXArray(ys, [1, spatialCells, 1]))
    }

    let cameras: [String]
    let parameters: [MLXArray]
    let posX: MLXArray
    let posY: MLXArray

    /// Encode one camera batch `[B, 45, 80, 3]` (Float32 in `[-1, 1]`) into `[B, 64]` spatial coordinates.
    private func encodeCamera(_ image: MLXArray, offset: Int) -> MLXArray {
        let p = parameters
        let h0 = MLX.maximum(MLX.conv2d(image, p[offset], stride: 2, padding: 2) + p[offset + 1], Float(0))
        let h1 = MLX.maximum(MLX.conv2d(h0, p[offset + 2], stride: 2, padding: 1) + p[offset + 3], Float(0))
        let logits = (MLX.conv2d(h1, p[offset + 4], stride: 1, padding: 1) + p[offset + 5])
            .reshaped(-1, Self.spatialCells, Self.spatialChannels)
        let attn = MLX.softmax(logits, axis: 1)
        let expX = MLX.sum(attn * posX, axis: 1)
        let expY = MLX.sum(attn * posY, axis: 1)
        return concatenated([expX, expY], axis: 1)
    }

    func forward(
        cameraBatches: [MLXArray],
        q: MLXArray,
        qVel: MLXArray,
        qCenter: MLXArray,
        qScale: MLXArray,
        vCenter: MLXArray,
        vScale: MLXArray
    ) -> MLXArray {
        var features = [MLXArray]()
        features.reserveCapacity(cameras.count + 2)
        for i in cameras.indices {
            features.append(encodeCamera(cameraBatches[i], offset: i * Self.paramsPerCamera))
        }
        let qNorm = MLX.clip((q - qCenter) / qScale, min: -4, max: 4)
        let vNorm = MLX.clip((qVel - vCenter) / vScale, min: -4, max: 4)
        features.append(qNorm)
        features.append(vNorm)
        let z = features.count == 1 ? features[0] : concatenated(features, axis: 1)

        let d = cameras.count * Self.paramsPerCamera
        let p = parameters
        let h0 = MLX.tanh(matmul(z, p[d].T) + p[d + 1])
        let h1 = MLX.tanh(matmul(h0, p[d + 2].T) + p[d + 3]) + h0 * 0.5
        return MLX.tanh(matmul(h1, p[d + 4].T) + p[d + 5])
    }
}

/// Stateful runtime wrapper for a Spatial Softmax `ACT-v2` checkpoint with velocity tracking and chunk ensembling.
final class VisualACTRuntime {
    let weights: Weights
    let net: VisualACTNetwork
    let joints: Int
    let chunkSize: Int
    let cameras: [String]
    private var buffer: ActionChunkBuffer
    private var previousQ: [Float]?

    init(weights: Weights, metadata: [String: String], joints: Int) throws {
        guard metadata["architecture"] == "ACT-v2" else {
            throw RuntimeError.invalid("expected ACT-v2 architecture metadata")
        }
        guard let rawChunk = metadata["chunk_size"], let chunkSize = Int(rawChunk),
            chunkSize >= 1, chunkSize <= 64
        else { throw RuntimeError.invalid("ACT-v2 chunk_size metadata") }
        let decay = metadata["ensemble_decay"].flatMap(Double.init) ?? 0.05
        let rawCameras = metadata["cameras"] ?? ""
        let cameras = rawCameras.isEmpty
            ? []
            : rawCameras.split(separator: ",").map { String($0).trimmingCharacters(in: .whitespaces) }
        guard Set(cameras).count == cameras.count, cameras.allSatisfy({ !$0.isEmpty }) else {
            throw RuntimeError.invalid("ACT-v2 cameras metadata")
        }

        let inDim = cameras.count * VisualACTNetwork.visualDimPerCamera + joints * 2
        let outDim = chunkSize * joints
        let hidden = VisualACTNetwork.hidden

        var expected: [String: [Int]] = [
            "q_center": [joints], "q_scale": [joints],
            "v_center": [joints], "v_scale": [joints],
            "limits": [joints], "low": [joints], "high": [joints],
            VisualACTNetwork.decoderKeys[0]: [hidden, inDim],
            VisualACTNetwork.decoderKeys[1]: [hidden],
            VisualACTNetwork.decoderKeys[2]: [hidden, hidden],
            VisualACTNetwork.decoderKeys[3]: [hidden],
            VisualACTNetwork.decoderKeys[4]: [outDim, hidden],
            VisualACTNetwork.decoderKeys[5]: [outDim],
        ]
        for cam in cameras {
            let ck = VisualACTNetwork.cameraKeys(for: cam)
            expected[ck[0]] = [16, 5, 5, 3]
            expected[ck[1]] = [16]
            expected[ck[2]] = [24, 3, 3, 16]
            expected[ck[3]] = [24]
            expected[ck[4]] = [32, 3, 3, 24]
            expected[ck[5]] = [32]
        }

        for (key, shape) in expected {
            guard let array = weights[key], array.shape == shape, array.dtype == .float32,
                array.asArray(Float.self).allSatisfy(\.isFinite)
            else { throw RuntimeError.invalid("invalid ACT-v2 weights " + key) }
        }

        let low = weights["low"]!.asArray(Float.self)
        let high = weights["high"]!.asArray(Float.self)
        let bounds = zip(low, high).map { $0...$1 }
        let (posX, posY) = VisualACTNetwork.coordinateGrids()
        let paramKeys = VisualACTNetwork.parameterKeys(cameras: cameras)

        self.weights = weights
        self.joints = joints
        self.chunkSize = chunkSize
        self.cameras = cameras
        self.net = VisualACTNetwork(
            cameras: cameras,
            parameters: paramKeys.map { weights[$0]! },
            posX: posX,
            posY: posY)
        self.buffer = try ActionChunkBuffer(
            joints: joints, chunkSize: chunkSize, ensembleDecay: decay, bounds: bounds)
    }

    func reset() {
        buffer.reset()
        previousQ = nil
    }

    func action(_ q: [Float], frames: [String: [UInt8]] = [:]) throws -> [Float] {
        guard q.count == joints, q.allSatisfy(\.isFinite) else {
            throw RuntimeError.invalid("ACT-v2 joint input")
        }
        let qVel: [Float]
        if let prev = previousQ {
            qVel = zip(q, prev).map { $0 - $1 }
        } else {
            qVel = [Float](repeating: 0, count: joints)
        }
        previousQ = q

        var camBatches = [MLXArray]()
        camBatches.reserveCapacity(cameras.count)
        for cam in cameras {
            guard let bytes = frames[cam], bytes.count == RGBFrame.byteCount else {
                throw RuntimeError.invalid("ACT-v2 missing or invalid RGBFrame for camera " + cam)
            }
            let raw = MLXArray(bytes, [1, VisualACTNetwork.frameHeight, VisualACTNetwork.frameWidth, 3])
            camBatches.append(raw.asType(.float32) * Float(2.0 / 255.0) - Float(1.0))
        }

        let pred = net.forward(
            cameraBatches: camBatches,
            q: MLXArray(q, [1, joints]),
            qVel: MLXArray(qVel, [1, joints]),
            qCenter: weights["q_center"]!,
            qScale: weights["q_scale"]!,
            vCenter: weights["v_center"]!,
            vScale: weights["v_scale"]!
        ).reshaped(chunkSize, joints)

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

enum VisualACTTrainer {
    struct Config {
        var cameras: [String]
        var chunkSize: Int = 12
        var ensembleDecay: Double = 0.05
        var steps: Int = 1200
        var batchSize: Int = 64
        var learningRate: Float = 1.5e-3
        var minLearningRate: Float = 1.5e-4
        var weightDecay: Float = 1e-4
        var qNoiseStd: Float = 0.004
        var vNoiseStd: Float = 0.002
        var colorJitter: Float = 0.04
        var seed: UInt64 = 42
    }

    /// Train `ACT-v2` (joints-only, single-camera Spatial Softmax CNN, or multi-camera Spatial Softmax CNN)
    /// directly from verified `VisualDemonstration` episodes with compact `UInt8` frames.
    static func train(
        _ episodes: [VisualDemonstration],
        to url: URL,
        metadata: [String: String],
        config: Config,
        progress: (Int) throws -> Void = { _ in }
    ) throws -> Float {
        guard !episodes.isEmpty, config.chunkSize >= 1, config.chunkSize <= 64,
            config.steps >= 1, config.batchSize >= 1,
            Set(config.cameras).count == config.cameras.count,
            config.cameras.allSatisfy({ !$0.isEmpty })
        else { throw RuntimeError.invalid("invalid ACT-v2 training configuration") }

        let cameras = config.cameras
        let chunkSize = config.chunkSize
        guard let width = episodes.first?.states.first?.count, width > 0 else {
            throw RuntimeError.invalid("empty ACT-v2 episodes")
        }

        var states = Batch()
        var velocities = Batch()
        var chunks = Batch()
        var allActions = Batch()
        var perCameraArrays = [[MLXArray]](repeating: [], count: cameras.count)

        for episode in episodes {
            let t = episode.states.count
            guard t > 0, episode.actions.count == t else {
                throw RuntimeError.invalid("unaligned ACT-v2 episode lengths")
            }
            for (ci, cam) in cameras.enumerated() {
                guard let arr = episode.frames[cam],
                    arr.shape == [t, VisualACTNetwork.frameHeight, VisualACTNetwork.frameWidth, 3],
                    arr.dtype == .uint8
                else {
                    throw RuntimeError.invalid("missing or malformed UInt8 frames for camera " + cam)
                }
                perCameraArrays[ci].append(arr)
            }
            for i in 0..<t {
                let q = episode.states[i]
                let a = episode.actions[i]
                guard q.count == width, q.allSatisfy(\.isFinite),
                    a.count == width, a.allSatisfy(\.isFinite)
                else { throw RuntimeError.invalid("nonfinite ACT-v2 state or action") }
                let vel: [Float] = i == 0
                    ? [Float](repeating: 0, count: width)
                    : zip(q, episode.states[i - 1]).map { $0 - $1 }
                var flat = [Float]()
                flat.reserveCapacity(chunkSize * width)
                for offset in 0..<chunkSize {
                    let target = episode.actions[Swift.min(i + offset, t - 1)]
                    for j in 0..<width { flat.append(target[j] - q[j]) }
                }
                states.append(q)
                velocities.append(vel)
                chunks.append(flat)
                allActions.append(a)
            }
        }

        let totalSamples = states.count
        guard totalSamples >= 2 else { throw RuntimeError.invalid("insufficient ACT-v2 samples") }
        MLXRandom.seed(config.seed)

        let qAll = MLXArray(states)
        let vAll = MLXArray(velocities)
        let qCenter = MLX.mean(qAll, axis: 0)
        let qScale = MLX.maximum(MLX.std(qAll, axis: 0), 0.05)
        let vCenter = MLX.mean(vAll, axis: 0)
        let vScale = MLX.maximum(MLX.std(vAll, axis: 0), 0.01)

        // Keep frame tensors in compact UInt8 until each minibatch is sampled.
        var camTensors = [MLXArray]()
        camTensors.reserveCapacity(cameras.count)
        for ci in cameras.indices {
            let stacked = perCameraArrays[ci].count == 1
                ? perCameraArrays[ci][0]
                : concatenated(perCameraArrays[ci], axis: 0)
            eval(stacked)
            // Verify the camera stream is non-static by sampling up to 64 evenly spaced frames.
            let probeCount = Swift.min(64, totalSamples)
            let probeStride = Swift.max(1, totalSamples / probeCount)
            let probeIdx = MLXArray((0..<probeCount).map { Int32(Swift.min(totalSamples - 1, $0 * probeStride)) })
            let probe = take(stacked, probeIdx, axis: 0).asType(.float32) * Float(1.0 / 255.0)
            let spread = MLX.max(MLX.max(probe, axis: 0) - MLX.min(probe, axis: 0)).item(Float.self)
            guard spread >= 0.002 else {
                throw RuntimeError.invalid("static camera " + cameras[ci])
            }
            camTensors.append(stacked)
        }

        let rawChunks = MLXArray(chunks).reshaped(-1, chunkSize, width)
        // Leave 5% headroom so tanh targets remain in [-0.952, 0.952] with non-vanishing gradients.
        let limits = MLX.maximum(MLX.max(MLX.max(MLX.abs(rawChunks), axis: 0), axis: 0) * Float(1.05), 1e-4)
        let yAll = (rawChunks / limits.reshaped(1, 1, width)).reshaped(-1, chunkSize * width)
        let actionsArray = MLXArray(allActions)
        let low = MLX.min(actionsArray, axis: 0)
        let high = MLX.max(actionsArray, axis: 0)
        eval(qAll, vAll, qCenter, qScale, vCenter, vScale, limits, yAll, low, high)

        func kaimingUniform(_ shape: [Int], fanIn: Int) -> MLXArray {
            let bound = (6.0 / Float(Swift.max(1, fanIn))).squareRoot()
            return MLXRandom.uniform(-bound..<bound, shape)
        }
        func xavierUniform(_ shape: [Int], fanIn: Int) -> MLXArray {
            let bound = 1.0 / Float(Swift.max(1, fanIn)).squareRoot()
            return MLXRandom.uniform(-bound..<bound, shape)
        }

        var p = [MLXArray]()
        var decayMask = [Bool]()
        for _ in cameras {
            p.append(kaimingUniform([16, 5, 5, 3], fanIn: 5 * 5 * 3)); decayMask.append(true)
            p.append(MLXArray.zeros([16])); decayMask.append(false)
            p.append(kaimingUniform([24, 3, 3, 16], fanIn: 3 * 3 * 16)); decayMask.append(true)
            p.append(MLXArray.zeros([24])); decayMask.append(false)
            p.append(xavierUniform([32, 3, 3, 24], fanIn: 3 * 3 * 24)); decayMask.append(true)
            p.append(MLXArray.zeros([32])); decayMask.append(false)
        }
        let inDim = cameras.count * VisualACTNetwork.visualDimPerCamera + width * 2
        let hidden = VisualACTNetwork.hidden
        let outDim = chunkSize * width
        p.append(xavierUniform([hidden, inDim], fanIn: inDim)); decayMask.append(true)
        p.append(MLXArray.zeros([hidden])); decayMask.append(false)
        p.append(xavierUniform([hidden, hidden], fanIn: hidden)); decayMask.append(true)
        p.append(MLXArray.zeros([hidden])); decayMask.append(false)
        p.append(xavierUniform([outDim, hidden], fanIn: hidden)); decayMask.append(true)
        p.append(MLXArray.zeros([outDim])); decayMask.append(false)

        let paramCount = p.count
        var m = p.map { MLXArray.zeros($0.shape) }
        var v = p.map { MLXArray.zeros($0.shape) }
        let (posX, posY) = VisualACTNetwork.coordinateGrids()
        eval(p + m + v + [posX, posY])

        let gradient = valueAndGrad(
            { args in
                let params = Array(args.prefix(paramCount))
                let qBatch = args[paramCount]
                let vBatch = args[paramCount + 1]
                let yBatch = args[paramCount + 2]
                let camBatches = Array(args.dropFirst(paramCount + 3))
                let net = VisualACTNetwork(
                    cameras: cameras, parameters: params, posX: posX, posY: posY)
                let pred = net.forward(
                    cameraBatches: camBatches,
                    q: qBatch,
                    qVel: vBatch,
                    qCenter: qCenter,
                    qScale: qScale,
                    vCenter: vCenter,
                    vScale: vScale)
                let diff = pred - yBatch
                let l1 = MLX.mean(MLX.abs(diff))
                let mse = MLX.mean(MLX.square(diff))
                var total = Float(0.7) * l1 + Float(0.3) * mse
                if chunkSize > 1 {
                    let seq = pred.reshaped(-1, chunkSize, width)
                    let smooth = MLX.mean(MLX.square(
                        seq[0..., 1..<chunkSize, 0...] - seq[0..., 0..<(chunkSize - 1), 0...]))
                    total = total + Float(0.04) * smooth
                }
                return [total]
            }, argumentNumbers: 0..<paramCount)

        // Chunked loss measurement keeps peak unified memory bounded on 16 GB hosts.
        func measureLoss() -> Float {
            let evalBatch = 256
            let net = VisualACTNetwork(cameras: cameras, parameters: p, posX: posX, posY: posY)
            var weightedSum: Double = 0
            var start = 0
            while start < totalSamples {
                let end = Swift.min(totalSamples, start + evalBatch)
                let count = end - start
                let idx = MLXArray((start..<end).map(Int32.init))
                let qSlice = take(qAll, idx, axis: 0)
                let vSlice = take(vAll, idx, axis: 0)
                let ySlice = take(yAll, idx, axis: 0)
                let camSlices = camTensors.map { cam in
                    take(cam, idx, axis: 0).asType(.float32) * Float(2.0 / 255.0) - Float(1.0)
                }
                let pred = net.forward(
                    cameraBatches: camSlices,
                    q: qSlice,
                    qVel: vSlice,
                    qCenter: qCenter,
                    qScale: qScale,
                    vCenter: vCenter,
                    vScale: vScale)
                let scaled = (pred.reshaped(-1, chunkSize, width) - ySlice.reshaped(-1, chunkSize, width))
                    * limits.reshaped(1, 1, width)
                let batchMse = MLX.mean(MLX.square(scaled)).item(Float.self)
                weightedSum += Double(batchMse) * Double(count)
                start = end
            }
            return Float(weightedSum / Double(totalSamples))
        }

        let initial = measureLoss()
        let batch = Swift.min(config.batchSize, totalSamples)
        let beta1: Float = 0.9
        let beta2: Float = 0.999

        for step in 1...config.steps {
            try progress(step)
            let frac = Double(step - 1) / Double(Swift.max(1, config.steps - 1))
            let cosine = Float(0.5 * (1.0 + Foundation.cos(Double.pi * frac)))
            let lr = config.minLearningRate + (config.learningRate - config.minLearningRate) * cosine

            let ids = MLXRandom.randInt(0..<totalSamples, [batch])
            var qBatch = take(qAll, ids, axis: 0)
            var vBatch = take(vAll, ids, axis: 0)
            let yBatch = take(yAll, ids, axis: 0)
            if config.qNoiseStd > 0 {
                qBatch = qBatch + MLXRandom.normal(qBatch.shape) * config.qNoiseStd
            }
            if config.vNoiseStd > 0 {
                vBatch = vBatch + MLXRandom.normal(vBatch.shape) * config.vNoiseStd
            }

            var camBatches = [MLXArray]()
            camBatches.reserveCapacity(cameras.count)
            for ci in cameras.indices {
                var img = take(camTensors[ci], ids, axis: 0).asType(.float32) * Float(2.0 / 255.0) - Float(1.0)
                if config.colorJitter > 0 {
                    let jitter = config.colorJitter
                    let contrast = MLXRandom.uniform((1.0 - jitter)..<(1.0 + jitter), [batch, 1, 1, 1])
                    let brightness = MLXRandom.uniform((-jitter)..<jitter, [batch, 1, 1, 1])
                    img = MLX.clip(img * contrast + brightness, min: -1, max: 1)
                }
                camBatches.append(img)
            }

            let (_, g) = gradient(p + [qBatch, vBatch, yBatch] + camBatches)
            let bc1 = Float(1.0 - Foundation.pow(Double(beta1), Double(step)))
            let bc2 = Float(1.0 - Foundation.pow(Double(beta2), Double(step)))
            let stepScale = lr * bc2.squareRoot() / bc1

            for i in p.indices {
                m[i] = beta1 * m[i] + (1.0 - beta1) * g[i]
                v[i] = beta2 * v[i] + (1.0 - beta2) * MLX.square(g[i])
                if decayMask[i] && config.weightDecay > 0 {
                    p[i] = p[i] * (1.0 - lr * config.weightDecay)
                }
                p[i] = p[i] - stepScale * m[i] / (MLX.sqrt(v[i]) + 1e-8)
            }
            eval(p + m + v)
        }

        let final = measureLoss()
        guard final.isFinite && final < initial else {
            throw RuntimeError.invalid("ACT-v2 training failed to reduce loss (\(initial) -> \(final))")
        }

        var weights: Weights = [
            "q_center": qCenter, "q_scale": qScale,
            "v_center": vCenter, "v_scale": vScale,
            "limits": limits, "low": low, "high": high,
        ]
        let paramKeys = VisualACTNetwork.parameterKeys(cameras: cameras)
        for i in p.indices {
            weights[paramKeys[i]] = p[i]
        }

        var outMeta = metadata
        outMeta["architecture"] = "ACT-v2"
        outMeta["cameras"] = cameras.joined(separator: ",")
        outMeta["frame_height"] = String(VisualACTNetwork.frameHeight)
        outMeta["frame_width"] = String(VisualACTNetwork.frameWidth)
        outMeta["chunk_size"] = String(chunkSize)
        outMeta["ensemble_decay"] = String(config.ensembleDecay)
        outMeta["hidden"] = String(hidden)
        outMeta["spatial_channels"] = String(VisualACTNetwork.spatialChannels)
        outMeta["visual"] = cameras.isEmpty ? "false" : "true"
        outMeta["seed"] = String(config.seed)
        outMeta["steps"] = String(config.steps)
        outMeta["initial_mse"] = String(initial)
        outMeta["mse"] = String(final)
        try checkpoint(weights, url, outMeta)
        return final
    }
}
