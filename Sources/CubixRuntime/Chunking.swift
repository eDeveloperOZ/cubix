import Foundation

/// Deterministic temporal-ensembling buffer for action-chunked policies (ACT).
///
/// At control step `t`, `push(_:)` records a newly predicted chunk of shape
/// `[chunkSize, joints]`. `nextAction()` combines all active overlapping chunk
/// predictions targeting step `t` using exponential age weights
/// `w(age) = exp(-ensembleDecay * age)` where `age = 0` is the newest prediction.
public struct ActionChunkBuffer {
    public let joints: Int
    public let chunkSize: Int
    public let ensembleDecay: Double
    public let bounds: [ClosedRange<Float>]?

    private struct Entry {
        let startStep: Int
        let actions: [[Float]]
    }

    private var entries = [Entry]()
    public private(set) var currentStep: Int = 0

    public init(
        joints: Int,
        chunkSize: Int,
        ensembleDecay: Double = 0.01,
        bounds: [ClosedRange<Float>]? = nil
    ) throws {
        guard joints > 0, chunkSize > 0, ensembleDecay.isFinite, ensembleDecay >= 0 else {
            throw RuntimeError.invalid("action chunk configuration")
        }
        if let bounds {
            guard bounds.count == joints,
                bounds.allSatisfy({ $0.lowerBound.isFinite && $0.upperBound.isFinite && $0.lowerBound <= $0.upperBound })
            else { throw RuntimeError.invalid("action chunk bounds") }
        }
        self.joints = joints
        self.chunkSize = chunkSize
        self.ensembleDecay = ensembleDecay
        self.bounds = bounds
    }

    public mutating func reset() {
        entries.removeAll(keepingCapacity: true)
        currentStep = 0
    }

    public mutating func push(_ chunk: [[Float]]) throws {
        guard chunk.count == chunkSize,
            chunk.allSatisfy({ $0.count == joints && $0.allSatisfy(\.isFinite) })
        else { throw RuntimeError.invalid("action chunk shape") }
        entries.append(Entry(startStep: currentStep, actions: chunk))
        let cutoff = currentStep - chunkSize + 1
        if entries.count > chunkSize {
            entries.removeAll { $0.startStep < cutoff }
        }
    }

    public mutating func nextAction() throws -> [Float] {
        var numerator = [Double](repeating: 0, count: joints)
        var denominator = 0.0
        for entry in entries {
            let offset = currentStep - entry.startStep
            guard offset >= 0, offset < chunkSize else { continue }
            let weight = exp(-ensembleDecay * Double(offset))
            let row = entry.actions[offset]
            for j in 0..<joints { numerator[j] += weight * Double(row[j]) }
            denominator += weight
        }
        guard denominator > 0 else { throw RuntimeError.invalid("empty action chunk buffer") }
        var action = [Float](repeating: 0, count: joints)
        for j in 0..<joints {
            var value = Float(numerator[j] / denominator)
            if let range = bounds?[j] {
                value = min(range.upperBound, max(range.lowerBound, value))
            }
            action[j] = value
        }
        currentStep += 1
        return action
    }

    public mutating func step(with chunk: [[Float]]) throws -> [Float] {
        try push(chunk)
        return try nextAction()
    }
}
