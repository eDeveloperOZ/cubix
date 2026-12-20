import Foundation

/// Frozen, disjoint train / validation / held-out index partition.
/// Uses `ResetStream` for deterministic cross-language parity with Python.
public struct SplitManifest: Codable, Equatable {
    public let version: Int
    public let seed: UInt32
    public let total: Int
    public let train: [Int]
    public let validation: [Int]
    public let heldOut: [Int]

    public init(
        total: Int,
        seed: UInt32,
        validationRatio: Double = 0.2,
        heldOutRatio: Double = 0.2
    ) throws {
        guard total >= 3, validationRatio.isFinite, heldOutRatio.isFinite,
            validationRatio >= 0, heldOutRatio > 0, validationRatio + heldOutRatio < 1
        else { throw RuntimeError.invalid("split parameters") }

        var indices = Array(0..<total)
        var rng = ResetStream(seed: seed, round: 0)
        for i in stride(from: total - 1, through: 1, by: -1) {
            let j = min(i, Int(rng.uniform() * Double(i + 1)))
            indices.swapAt(i, j)
        }

        let heldCount = max(1, Int((Double(total) * heldOutRatio).rounded(.down)))
        let valCount = validationRatio > 0 ? max(1, Int((Double(total) * validationRatio).rounded(.down))) : 0
        let trainCount = total - heldCount - valCount
        guard trainCount >= 1 else { throw RuntimeError.invalid("split leaves no training items") }

        version = 1
        self.seed = seed
        self.total = total
        train = indices[0..<trainCount].sorted()
        validation = indices[trainCount..<(trainCount + valCount)].sorted()
        heldOut = indices[(trainCount + valCount)..<total].sorted()
        try validate()
    }

    public init(version: Int = 1, seed: UInt32, total: Int, train: [Int], validation: [Int], heldOut: [Int]) throws {
        self.version = version
        self.seed = seed
        self.total = total
        self.train = train
        self.validation = validation
        self.heldOut = heldOut
        try validate()
    }

    public func validate() throws {
        guard version == 1, total >= 2, !train.isEmpty, !heldOut.isEmpty else {
            throw RuntimeError.invalid("invalid split manifest")
        }
        let all = train + validation + heldOut
        let unique = Set(all)
        guard all.count == total, unique.count == total,
            unique.allSatisfy({ $0 >= 0 && $0 < total })
        else { throw RuntimeError.invalid("overlapping or incomplete split") }
    }
}

/// Aggregated metrics with explicit denominators for one evaluation condition.
public struct ConditionMetrics: Codable, Equatable {
    public let name: String
    public let passed: Int
    public let total: Int
    public let successRate: Double
    public let meanReward: Double
    public let medianReward: Double
    public let minReward: Double
    public let maxReward: Double

    public init(name: String, scores: [Score]) throws {
        guard !name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, !scores.isEmpty,
            scores.allSatisfy({ $0.reward.isFinite })
        else { throw RuntimeError.invalid("condition scores") }

        self.name = name
        total = scores.count
        passed = scores.filter(\.success).count
        successRate = Double(passed) / Double(total)
        let sorted = scores.map { Double($0.reward) }.sorted()
        meanReward = sorted.reduce(0, +) / Double(total)
        let mid = total / 2
        medianReward = total.isMultiple(of: 2) ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid]
        minReward = sorted.first!
        maxReward = sorted.last!
    }
}

/// Structured multi-condition comparison report (baselines, held-out, negative controls).
public struct EvaluationReport: Codable, Equatable {
    public let experimentID: String
    public let conditions: [ConditionMetrics]

    public init(experimentID: String, conditions: [ConditionMetrics]) throws {
        guard !experimentID.isEmpty, !conditions.isEmpty,
            Set(conditions.map(\.name)).count == conditions.count
        else { throw RuntimeError.invalid("evaluation report") }
        self.experimentID = experimentID
        self.conditions = conditions
    }

    public func summaryMarkdown() -> String {
        var lines = [
            "| Condition | Passed | Success rate | Mean reward | Median reward |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for c in conditions {
            let pct = String(format: "%.1f%%", c.successRate * 100)
            let mean = String(format: "%.4f", c.meanReward)
            let med = String(format: "%.4f", c.medianReward)
            lines.append("| \(c.name) | \(c.passed)/\(c.total) | \(pct) | \(mean) | \(med) |")
        }
        return lines.joined(separator: "\n")
    }
}
