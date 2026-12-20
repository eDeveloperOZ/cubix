import Foundation

/// Tolerance specification for a pose target, optionally expressed relative to
/// another body's live pose and optionally requiring physical support/contact.
public struct RelativePoseTolerance: Codable, Equatable {
    public let distanceMM: Double
    public let degrees: Double?
    public let requireContact: Bool

    public init(mm: Double, degrees: Double? = nil, requireContact: Bool = false) throws {
        guard mm.isFinite, mm > 0 else { throw RuntimeError.invalid("distance tolerance") }
        if let degrees {
            guard degrees.isFinite, degrees > 0, degrees <= 180 else {
                throw RuntimeError.invalid("angle tolerance")
            }
        }
        self.distanceMM = mm
        self.degrees = degrees
        self.requireContact = requireContact
    }
}

/// One ordered manipulation stage referencing a target slot in the 7-channel
/// per-target sample tensor:
/// `[relX, relY, relZ, posErrMM, angErrDeg, approachM, contactFlag]`.
public struct StageGoal: Codable, Equatable {
    public let name: String
    public let targetIndex: Int
    public let tolerance: RelativePoseTolerance
    public let minHold: Int
    public let holdUntilEnd: Bool

    public init(
        name: String,
        targetIndex: Int,
        tolerance: RelativePoseTolerance,
        minHold: Int = 1,
        holdUntilEnd: Bool = true
    ) throws {
        guard !name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
            targetIndex >= 0, minHold >= 1
        else { throw RuntimeError.invalid("stage goal") }
        self.name = name
        self.targetIndex = targetIndex
        self.tolerance = tolerance
        self.minHold = minHold
        self.holdUntilEnd = holdUntilEnd
    }
}

/// Detailed diagnostic score for relative-pose and multi-stage manipulation tasks.
public struct ManipulationScore: Equatable {
    public let success: Bool
    public let reward: Float
    public let stagesCompleted: Int
    public let orderViolations: Int
    public let contactViolations: Int

    public init(
        success: Bool,
        reward: Float,
        stagesCompleted: Int,
        orderViolations: Int,
        contactViolations: Int
    ) {
        self.success = success
        self.reward = reward
        self.stagesCompleted = stagesCompleted
        self.orderViolations = orderViolations
        self.contactViolations = contactViolations
    }

    public var score: Score { Score(success: success, reward: reward) }
}

public enum ManipulationObjective {
    public static let channelsPerTarget = 7

    /// Score ordered relative-pose targets with optional orientation and contact checks.
    /// Each frame row contains `worlds` entries of `targets * 7` finite Float32 values:
    /// `[relX, relY, relZ, posErrMM, angErrDeg, approachM, contactFlag]`.
    public static func scoreRelative(
        _ frames: [Batch],
        tolerances: [RelativePoseTolerance],
        hold: Int
    ) throws -> [ManipulationScore] {
        guard !tolerances.isEmpty, let first = frames.first, let width = first.first?.count,
            width == tolerances.count * channelsPerTarget, hold > 0, frames.count > hold,
            frames.allSatisfy({ batch in
                batch.count == first.count && batch.allSatisfy { $0.count == width && $0.allSatisfy(\.isFinite) }
            })
        else { throw RuntimeError.invalid("relative pose dimensions") }

        let tailStart = frames.count - hold
        return first.indices.map { world in
            let rows = frames.map { $0[world] }
            var previous = 0
            var orderViolations = 0
            var contactViolations = 0
            var milestones = 0
            var reward = 0.0

            for (j, limit) in tolerances.enumerated() {
                let k = channelsPerTarget * j
                var arrival = 0
                var approach = Double.infinity

                for (i, row) in rows.enumerated() {
                    let posRatio = Double(row[k + 3]) / limit.distanceMM
                    let angRatio = limit.degrees.map { Double(row[k + 4]) / $0 } ?? 0.0
                    let contactOK = !limit.requireContact || row[k + 6] >= 0.5
                    let satisfied = posRatio <= 1.0 && angRatio <= 1.0 && contactOK
                    if !satisfied { arrival = i + 1 }
                    if limit.requireContact && i >= tailStart && !contactOK { contactViolations += 1 }
                    approach = min(approach, Double(row[k + 5]))
                    let err = posRatio + angRatio + (contactOK ? 0.0 : 1.0)
                    if i == 0 { reward += log1p(err) }
                    if i >= tailStart { reward -= log1p(err) / Double(hold) }
                }

                reward -= approach
                if arrival < previous { orderViolations += 1 }
                previous = arrival
                if milestones == j && arrival <= tailStart { milestones += 1 }
            }

            let ok = milestones == tolerances.count && orderViolations == 0 && contactViolations == 0
            let shaped = (reward + Double(milestones)) / Double(tolerances.count) - Double(orderViolations)
            return ManipulationScore(
                success: ok,
                reward: Float(shaped) + (ok ? 3 : 0),
                stagesCompleted: milestones,
                orderViolations: orderViolations,
                contactViolations: contactViolations
            )
        }
    }

    /// Score sequential manipulation stages (including multiple stages referencing the
    /// same object or dependent objects, such as bowl flip followed by cube stack).
    public static func scoreStages(
        _ frames: [Batch],
        stages: [StageGoal],
        hold: Int
    ) throws -> [ManipulationScore] {
        guard !stages.isEmpty, let first = frames.first, let width = first.first?.count,
            width > 0, width.isMultiple(of: channelsPerTarget), hold > 0, frames.count > hold,
            frames.allSatisfy({ batch in
                batch.count == first.count && batch.allSatisfy { $0.count == width && $0.allSatisfy(\.isFinite) }
            })
        else { throw RuntimeError.invalid("stage episode dimensions") }

        let targetCount = width / channelsPerTarget
        guard stages.allSatisfy({ $0.targetIndex < targetCount && $0.minHold <= frames.count }) else {
            throw RuntimeError.invalid("stage target index")
        }

        let tailStart = frames.count - hold
        return first.indices.map { world in
            let rows = frames.map { $0[world] }
            var cursor = 0
            var completed = 0
            var orderViolations = 0
            var contactViolations = 0
            var progressSum = 0.0
            var tailSatisfied = true

            for stage in stages {
                let k = channelsPerTarget * stage.targetIndex
                let limit = stage.tolerance
                var streak = 0
                var firstWindowEnd: Int?
                var firstAnyCompletion: Int?
                var startErr = 0.0
                var bestErr = Double.infinity
                var tailOK = true

                for (i, row) in rows.enumerated() {
                    let posRatio = Double(row[k + 3]) / limit.distanceMM
                    let angRatio = limit.degrees.map { Double(row[k + 4]) / $0 } ?? 0.0
                    let contactOK = !limit.requireContact || row[k + 6] >= 0.5
                    let satisfied = posRatio <= 1.0 && angRatio <= 1.0 && contactOK
                    let err = posRatio + angRatio + (contactOK ? 0.0 : 1.0)
                    if i == 0 { startErr = err }
                    bestErr = min(bestErr, err)

                    if satisfied {
                        streak += 1
                        if streak >= stage.minHold {
                            if firstAnyCompletion == nil { firstAnyCompletion = i }
                            if firstWindowEnd == nil && i >= cursor { firstWindowEnd = i }
                        }
                    } else {
                        streak = 0
                        if stage.holdUntilEnd && i >= tailStart {
                            tailOK = false
                            if limit.requireContact && !contactOK { contactViolations += 1 }
                        }
                    }
                }

                progressSum += log1p(startErr) - log1p(bestErr)
                if let doneAt = firstWindowEnd {
                    completed += 1
                    cursor = doneAt
                } else if firstAnyCompletion != nil {
                    orderViolations += 1
                }
                if stage.holdUntilEnd && !tailOK { tailSatisfied = false }
            }

            let ok = completed == stages.count && orderViolations == 0 && tailSatisfied && contactViolations == 0
            let shaped = (progressSum + Double(completed)) / Double(stages.count) - Double(orderViolations)
            return ManipulationScore(
                success: ok,
                reward: Float(shaped) + (ok ? 3 : 0),
                stagesCompleted: completed,
                orderViolations: orderViolations,
                contactViolations: contactViolations
            )
        }
    }
}
