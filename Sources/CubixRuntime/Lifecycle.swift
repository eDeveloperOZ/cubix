import Foundation

/// Per-step episode lifecycle transition across a vectorized batch of worlds.
public struct WorldStepOutcome: Equatable {
    public let terminated: [Bool]
    public let truncated: [Bool]
    public let resetMask: [Bool]
    public let completedReturns: [Float]
    public let completedLengths: [Int]
    public let completedSuccesses: [Bool]

    public init(
        terminated: [Bool],
        truncated: [Bool],
        resetMask: [Bool],
        completedReturns: [Float],
        completedLengths: [Int],
        completedSuccesses: [Bool]
    ) {
        self.terminated = terminated
        self.truncated = truncated
        self.resetMask = resetMask
        self.completedReturns = completedReturns
        self.completedLengths = completedLengths
        self.completedSuccesses = completedSuccesses
    }
}

/// Independent per-world termination, truncation and episode-return tracker.
/// Callers apply `resetMask` to reset finished worlds without resetting active peers.
public struct WorldLifecycle: Equatable {
    public let worlds: Int
    public let maxSteps: Int
    public private(set) var steps: [Int]
    public private(set) var returns: [Float]
    public private(set) var totalCompleted: Int = 0
    public private(set) var totalSuccesses: Int = 0

    public init(worlds: Int, maxSteps: Int) throws {
        guard worlds > 0, maxSteps > 0 else { throw RuntimeError.invalid("world lifecycle dimensions") }
        self.worlds = worlds
        self.maxSteps = maxSteps
        steps = [Int](repeating: 0, count: worlds)
        returns = [Float](repeating: 0, count: worlds)
    }

    public mutating func resetAll(clearStats: Bool = false) {
        steps = [Int](repeating: 0, count: worlds)
        returns = [Float](repeating: 0, count: worlds)
        if clearStats {
            totalCompleted = 0
            totalSuccesses = 0
        }
    }

    public mutating func applyReset(mask: [Bool]) throws {
        guard mask.count == worlds else { throw RuntimeError.invalid("reset mask") }
        for w in 0..<worlds where mask[w] {
            steps[w] = 0
            returns[w] = 0
        }
    }

    public mutating func record(
        rewards: [Float],
        terminated: [Bool],
        successes: [Bool]
    ) throws -> WorldStepOutcome {
        guard rewards.count == worlds, terminated.count == worlds, successes.count == worlds,
            rewards.allSatisfy(\.isFinite)
        else { throw RuntimeError.invalid("world step record") }

        var trunc = [Bool](repeating: false, count: worlds)
        var mask = [Bool](repeating: false, count: worlds)
        var doneReturns = [Float]()
        var doneLengths = [Int]()
        var doneSuccesses = [Bool]()

        for w in 0..<worlds {
            steps[w] += 1
            returns[w] += rewards[w]
            let isTerm = terminated[w]
            let isTrunc = !isTerm && steps[w] >= maxSteps
            trunc[w] = isTrunc
            if isTerm || isTrunc {
                mask[w] = true
                doneReturns.append(returns[w])
                doneLengths.append(steps[w])
                doneSuccesses.append(successes[w])
                totalCompleted += 1
                if successes[w] { totalSuccesses += 1 }
            }
        }
        return WorldStepOutcome(
            terminated: terminated,
            truncated: trunc,
            resetMask: mask,
            completedReturns: doneReturns,
            completedLengths: doneLengths,
            completedSuccesses: doneSuccesses
        )
    }
}
