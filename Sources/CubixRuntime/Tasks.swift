import Foundation

public typealias Batch = [[Float]]
public enum RuntimeError: Error { case invalid(String) }

public protocol JointController {
    func commands(_ positions: Batch, goals: Batch) throws -> Batch
}

public struct Feedback: JointController {
    public let gain, limit: Float
    public init(gain: Float, limit: Float) {
        self.gain = gain
        self.limit = limit
    }

    public func commands(_ positions: Batch, goals: Batch) throws -> Batch {
        guard positions.count == goals.count, gain.isFinite, limit > 0 else {
            throw RuntimeError.invalid("feedback dimensions")
        }
        return try zip(positions, goals).map { row, target in
            guard row.count == target.count else { throw RuntimeError.invalid("joint count") }
            return zip(row, target).map { q, g in q + min(limit, max(-limit, (g - q) * gain)) }
        }
    }
}

public struct Score: Equatable {
    public let success: Bool
    public let reward: Float

    public init(success: Bool, reward: Float) {
        self.success = success
        self.reward = reward
    }
}

public struct PoseTolerance {
    public let distance: Double
    public let degrees: Double?
    public init(mm: Int, degrees: Int?) {
        self.distance = Double(mm)
        self.degrees = degrees.map(Double.init)
    }
}

public enum Objective {
    case joints(goals: Batch, tolerance: Float)
    case poses([PoseTolerance])
    case placement
    case relativePoses([RelativePoseTolerance])
    case stages([StageGoal])

    // Each row includes reset followed by post-action observations.
    public func score(_ frames: [Batch], hold: Int) throws -> [Score] {
        switch self {
        case .relativePoses(let limits):
            return try ManipulationObjective.scoreRelative(frames, tolerances: limits, hold: hold).map(\.score)
        case .stages(let goals):
            return try ManipulationObjective.scoreStages(frames, stages: goals, hold: hold).map(\.score)
        default:
            break
        }
        guard let first = frames.first, let width = first.first?.count, width > 0,
            hold > 0, frames.count > hold,
            frames.allSatisfy({ batch in
                batch.count == first.count && batch.allSatisfy { $0.count == width && $0.allSatisfy(\.isFinite) }
            })
        else { throw RuntimeError.invalid("episode dimensions") }
        return try first.indices.map { world in
            let rows = frames.map { $0[world] }
            switch self {
            case .joints(let goals, let tolerance):
                guard goals.count == first.count, goals[world].count == width, tolerance > 0 else {
                    throw RuntimeError.invalid("goal")
                }
                var sum: Double = 0
                var success = true
                for i in 1..<rows.count {
                    for j in 0..<width {
                        let error = abs(rows[i][j] - goals[world][j])
                        sum += Double(error)
                        if i >= rows.count - hold && error > tolerance { success = false }
                    }
                }
                return Score(
                    success: success, reward: (success ? 1 : 0) - Float(sum / Double((rows.count - 1) * width)))
            case .poses(let limits):
                guard width == limits.count * 6 else { throw RuntimeError.invalid("pose channels") }
                var previous = 0
                var violations = 0
                var milestones = 0
                var reward = 0.0
                for (j, limit) in limits.enumerated() {
                    let k = 6 * j
                    var arrival = 0
                    var approach = Double.infinity
                    for (i, row) in rows.enumerated() {
                        let position = Double(row[k + 3]) / limit.distance
                        let angle = limit.degrees.map { Double(row[k + 4]) / $0 } ?? 0
                        if position > 1 || angle > 1 { arrival = i + 1 }
                        approach = min(approach, Double(row[k + 5]))
                        if i == 0 { reward += log1p(position + angle) }
                        if i >= rows.count - hold { reward -= log1p(position + angle) / Double(hold) }
                    }
                    reward -= approach
                    if arrival < previous { violations += 1 }
                    previous = arrival
                    if milestones == j && arrival <= rows.count - hold { milestones += 1 }
                }
                let ok = milestones == limits.count && violations == 0
                reward = (reward + Double(milestones)) / Double(limits.count) - Double(violations)
                return Score(success: ok, reward: Float(reward) + (ok ? 3 : 0))
            case .placement:
                guard width == 9 else { throw RuntimeError.invalid("placement channels") }
                let lifted = rows.contains { $0[2] - rows[0][2] > 0.020 && $0[6] == 1 }
                let tail = rows.suffix(hold)
                var ok = lifted
                var error: Float = 0
                for r in tail {
                    let d = hypot(r[0] - r[3], r[1] - r[4])
                    error += d
                    ok = ok && d <= 0.012 && abs(r[2] - r[5] - 0.020) <= 0.003 && r[7] == 1 && r[8] >= 0.98
                }
                for j in 0..<6 {
                    let values = tail.map { $0[j] }
                    if values.max()! - values.min()! >= 0.002 { ok = false }
                }
                return Score(
                    success: ok, reward: (lifted ? 1 : 0) + (ok ? 2 : 0) - min(error / Float(hold) * 25, 1))
            case .relativePoses, .stages:
                throw RuntimeError.invalid("unreachable objective case")
            }
        }
    }
}

/// Match np.concatenate(..., axis=1) before sampling the flattened training set.
/// Each input is [time × its own world count, joints].
public func mergeRollouts(_ streams: [Batch], horizon: Int) throws -> Batch {
    guard horizon > 0, streams.allSatisfy({ !$0.isEmpty && $0.count.isMultiple(of: horizon) }) else {
        throw RuntimeError.invalid("training horizon")
    }
    var output = Batch()
    output.reserveCapacity(streams.reduce(0) { $0 + $1.count })
    for step in 0..<horizon {
        for stream in streams {
            let n = stream.count / horizon
            output += stream[step * n..<(step + 1) * n]
        }
    }
    return output
}
