import Foundation
import MLX

/// The calibrated tabletop example is separate from arbitrary editor projects.
final class Transfer {
    struct Grid: Decodable {
        let mm: [Int]
        let q: [[Double]]
    }
    struct Schedule: Decodable {
        let times: [Double]
        let phases: [String]
        let plans: [String: [[Double]]]
    }
    let grid: [Grid]
    let schedule: Schedule
    let run: URL
    let limits: Batch
    let low: [Int], high: [Int]
    var calibration = Batch(), validation = Batch(), live = [Float]()
    private var xy: Weights?, vision: Weights?

    init(folder: URL, run: URL, low: [Int], high: [Int]) throws {
        self.run = run
        self.low = low
        self.high = high
        let decoder = JSONDecoder()
        grid = try decoder.decode([Grid].self, from: Data(contentsOf: folder.appendingPathComponent("grid.json")))
        schedule = try decoder.decode(
            Schedule.self, from: Data(contentsOf: folder.appendingPathComponent("keyframes.json")))
        limits = try decoder.decode(
            Batch.self, from: Data(contentsOf: folder.appendingPathComponent("limits.json")))
    }

    static func interpolate(_ points: [[Double]], times: [Double], fps: Int, single: Bool = false) -> Batch {
        var index = 0
        return (0..<Int(ceil(times.last! * Double(fps)))).map { step in
            let time = Double(step) / Double(fps)
            while times[index + 1] <= time { index += 1 }
            let u = (time - times[index]) / (times[index + 1] - times[index])
            return zip(points[index], points[index + 1]).map { a, b in
                let delta = single ? Double(Float(b) - Float(a)) : b - a
                return Float(a + delta * u * u * (3 - 2 * u))
            }
        }
    }

    func basis(_ points: Batch, _ index: Int) -> MLXArray {
        func axis(_ i: Int) -> MLXArray {
            let x = MLXArray(points.map { $0[i] })
            let t = (x - Float(low[i])) * (2 / Float(high[i] - low[i])) - 1
            return stacked([MLXArray.ones(t.shape), t, t * t - 0.5, t * t * t - 0.85 * t], axis: 1)
        }
        let a = axis(index).reshaped(-1, 4, 1)
        let b = axis(index + 1).reshaped(-1, 1, 4)
        return (a * b).reshaped(-1, 16)
    }

    func train() throws {
        let points = grid.map { $0.mm.map(Float.init) }
        var w = Weights()
        for (name, index, range) in [("pick", 0, 0..<9), ("place", 2, 9..<15)] {
            let x = basis(points, index)
            let y = MLXArray(grid.map { $0.q[range].flatMap { $0.map(Float.init) } })
            w[name] = matmul(x.T, y) / sum(x * x, axis: 0).reshaped(-1, 1)
        }
        try checkpoint(w, run.appendingPathComponent("xy.safetensors"), ["architecture": "xy-v1"])
        xy = w
    }

    func plan(_ mm: [Int], visual: Bool, fps: Int) throws -> Batch {
        if xy == nil { xy = try loadArrays(url: run.appendingPathComponent("xy.safetensors")) }
        guard let pick = xy?["pick"], pick.shape == [16, 54], let place = xy?["place"], place.shape == [16, 36]
        else {
            throw RuntimeError.invalid("XY weights")
        }
        var point = mm.map(Float.init)
        if visual { point.replaceSubrange(0..<2, with: try estimate(live)) }
        let a = matmul(basis([point], 0), pick)
        let b = matmul(basis([point], 2), place)
        let frames = concatenated([a, b], axis: 1).rows(width: 6)
        let values = frames.map { row in
            row.indices.map { j in
                Double(Swift.min(limits[j][1] - 1e-6, Swift.max(limits[j][0] + 1e-6, row[j])))
            }
        }
        return Self.interpolate(values, times: schedule.times, fps: fps, single: true)
    }

    static func centroid(_ pixels: [UInt8]) throws -> [Float] {
        var x = 0
        var y = 0
        var count = 0
        for i in 0..<(640 * 360) {
            let r = Float(pixels[4 * i + 2])
            let g = Float(pixels[4 * i + 1])
            let b = Float(pixels[4 * i])
            if r > 75 && r > 1.48 * g && r > 1.42 * b && g < 1.32 * b + 5 {
                count += 1
                x += i % 640
                y += i / 640
            }
        }
        guard count >= 80 else { throw RuntimeError.invalid("Cube outside camera") }
        return [Float(x) / Float(count), Float(y) / Float(count)]
    }

    private func features(_ uv: MLXArray) -> MLXArray {
        let x = uv[0..., 0]
        let y = uv[0..., 1]
        return stacked([MLXArray.ones(x.shape), x, y, x * y, x * x, y * y], axis: 1)
    }

    func calibrate() throws {
        guard calibration.count == grid.count else { throw RuntimeError.invalid("calibration count") }
        let uv = MLXArray(calibration)
        let center = mean(uv, axis: 0)
        let scale = MLX.std(uv, axis: 0)
        guard MLX.min(scale).item(Float.self) >= 1 else { throw RuntimeError.invalid("image variation") }
        let design = features((uv - center) / scale)
        let labels = MLXArray(grid.map { $0.mm.prefix(2).map(Float.init) })
        let gram = matmul(design.T, design)
        let rhs = matmul(design.T, labels)
        let rate = 1 / sum(design * design)
        var w = MLXArray.zeros([6, 2])
        for i in 0..<800 {
            w = w - rate * (matmul(gram, w) - rhs)
            if i.isMultiple(of: 50) { eval(w) }
        }
        guard MLX.max(MLX.abs(matmul(design, w) - labels)).item(Float.self) <= 6 else {
            throw RuntimeError.invalid("calibration error")
        }
        let model = ["weights": w, "center": center, "scale": scale]
        try checkpoint(model, run.appendingPathComponent("vision.safetensors"), ["architecture": "wrist-v1"])
        vision = model
    }

    func estimate(_ point: [Float]) throws -> [Float] {
        if vision == nil { vision = try loadArrays(url: run.appendingPathComponent("vision.safetensors")) }
        guard point.count == 2, let center = vision?["center"], center.shape == [2],
            let scale = vision?["scale"], scale.shape == [2],
            let w = vision?["weights"], w.shape == [6, 2]
        else { throw RuntimeError.invalid("vision weights") }
        let x = features((MLXArray([point]) - center) / scale)
        let xy = matmul(x, w).asArray(Float.self)
        return try xy.indices.map { i in
            let a = Float(low[i])
            let b = Float(high[i])
            guard xy[i] >= a - 6, xy[i] <= b + 6 else { throw RuntimeError.invalid("outside wrist calibration") }
            return Swift.min(b, Swift.max(a, xy[i]))
        }
    }
}

extension Transfer {
    /// Separate one-dimensional tutorial. Match the original [3,time,joints]
    /// checkpoint and the order of the four expert rows.
    func tutorial(_ url: URL, fps: Int, offset: Int = 0) throws -> Batch {
        let weights: Weights
        if FileManager.default.fileExists(atPath: url.path) {
            weights = try loadArrays(url: url)
        } else {
            let offsets = [-6, -2, 2, 6]
            let x = MLXArray(offsets.map(Float.init)) / 6
            let center = mean(x * x)
            let basis = stacked([MLXArray.ones([4]), x, x * x - center], axis: 1)
            let samples = try offsets.map { value -> [Float] in
                guard let points = schedule.plans[String(value)] else { throw RuntimeError.invalid("demo offset") }
                return Self.interpolate(points, times: schedule.times, fps: fps).flatMap { $0 }
            }
            let fit = matmul(basis.T, MLXArray(samples)) / sum(basis * basis, axis: 0).reshaped(-1, 1)
            weights = [
                "weights": fit.reshaped(3, -1, 6), "scale": MLXArray([Float(6)]),
                "square_mean": center.reshaped(1),
            ]
            try checkpoint(weights, url, ["architecture": "transfer-v1"])
        }
        guard let w = weights["weights"], w.shape == [3, 248, 6], let scale = weights["scale"], scale.shape == [1],
            let center = weights["square_mean"], center.shape == [1], abs(offset) <= 6
        else {
            throw RuntimeError.invalid("tutorial weights")
        }
        let x = MLXArray([Float(offset)]) / scale
        let basis = stacked([MLXArray.ones([1]), x, x * x - center], axis: 1)
        return matmul(basis, w.transposed(1, 0, 2)).rows(width: 6)
    }
}
