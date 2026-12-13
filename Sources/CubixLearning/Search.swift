import Foundation
import MLX

struct FeedbackSearch {
    private var center = MLXArray(Float(0.16))
    private var noise = MLXArray(Float(0))
    private var gains = MLXArray(Float(0))

    mutating func start(_ count: Int, round: Int) {
        if round == 1 {
            MLXRandom.seed(42)
            center = MLXArray(Float(0.16))
        }
        noise = MLXRandom.normal([count, 1])
        gains = clip(center + noise * 0.1, min: 0.02, max: 0.85)
        eval(gains)
    }

    func action(_ q: Batch, goals: Batch) -> Batch {
        let x = MLXArray(q)
        let result = x + clip((MLXArray(goals) - x) * gains, min: -0.05, max: 0.05)
        return result.rows(width: q[0].count)
    }

    mutating func update(_ rewards: [Float]) -> MLXArray {
        let r = MLXArray(rewards, [rewards.count, 1])
        let advantage = (r - mean(r)) / (MLX.std(r) + 1e-6)
        center = clip(center + 0.006 * mean(advantage * noise) / 0.10, min: 0.02, max: 0.85)
        eval(center)
        return center.reshaped(1)
    }
}

extension MLXArray {
    func rows(width: Int) -> Batch {
        let flat = asArray(Float.self)
        return Swift.stride(from: 0, to: flat.count, by: width).map { Array(flat[$0..<$0 + width]) }
    }
}

struct TrajectorySearch {
    private var center = MLXArray(Float(0))
    private var candidates = MLXArray(Float(0))
    private var commands = MLXArray(Float(0))
    private var best = -Float.infinity
    private var winner = MLXArray(Float(0))

    mutating func plan(baseline: Batch, bounds: Batch, count: Int, round: Int, hold: Int) -> [Batch] {
        let width = bounds.count
        let horizon = baseline.count
        if round == 1 {
            MLXRandom.seed(42)
            best = -.infinity
            center = .zeros([1, 8, width])
        }
        let noise = MLXRandom.normal([count - 1, 8, width]) * (0.32 / sqrt(Float(round)))
        candidates = concatenated([center, center + noise])
        let offsets = concatenated([MLXArray.zeros([count, 1, width]), candidates], axis: 1)
        var indices = [Int]()
        var weights = [Float]()
        for t in 0..<horizon {
            let x = 8 * min(Double(t) / Double(max(1, horizon - hold)), 1)
            let i = min(Int(x), 7)
            let u = x - Double(i)
            indices.append(i)
            weights.append(Float(u * u * (3 - 2 * u)))
        }
        let w = MLXArray(weights, [1, horizon, 1])
        let a = take(offsets, MLXArray(indices), axis: 1)
        let b = take(offsets, MLXArray(indices.map { $0 + 1 }), axis: 1)
        let actions = MLXArray(baseline) + a * (1 - w) + b * w
        commands = clip(actions, min: MLXArray(bounds.map { $0[0] }), max: MLXArray(bounds.map { $0[1] }))
        let plans = commands.rows(width: width)
        return (0..<horizon).map { t in (0..<count).map { plans[$0 * horizon + t] } }
    }

    mutating func update(_ rewards: [Float]) -> MLXArray {
        let elite = argSort(-MLXArray(rewards))[0..<max(1, rewards.count / 2)]
        center = mean(candidates[elite], axis: 0, keepDims: true)
        if let i = rewards.indices.max(by: { rewards[$0] < rewards[$1] }), rewards[i] > best {
            best = rewards[i]
            winner = commands[i]
        }
        eval(center, winner)
        return winner
    }
}

struct PlacementSearch {
    private var center = MLXArray.zeros([1, 2])
    private var candidates = MLXArray(Float(0))

    mutating func offsets(count: Int, round: Int, seed: Int) -> Batch {
        if round == 1 {
            MLXRandom.seed(UInt64(seed))
            center = .zeros([1, 2])
        }
        let noise = MLXRandom.normal([count - 1, 2]) * (4 / sqrt(Float(round)))
        candidates = clip(concatenated([center, center + noise]), min: -12, max: 12)
        return candidates.rows(width: 2)
    }

    mutating func update(_ rewards: [Float], tail: ArraySlice<Batch>) -> MLXArray {
        let elite = argSort(-MLXArray(rewards))[0..<max(1, rewards.count / 2)]
        let errors = tail.flatMap { $0.map { [$0[0] - $0[3], $0[1] - $0[4]] } }
        let miss = mean(MLXArray(errors).reshaped(tail.count, rewards.count, 2), axis: 0) * 1000
        let corrected = candidates - clip(miss, min: -10, max: 10)
        let estimate = mean(corrected[elite], axis: 0, keepDims: true)
        center = clip(0.5 * center + 0.5 * estimate, min: -8, max: 8)
        eval(center)
        return center
    }
}
