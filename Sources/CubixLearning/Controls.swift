import Foundation

/// Deterministic shuffled-image negative control for visual policy evaluation.
/// Replaces the live RGB grid at each step with a real recorded frame drawn from
/// a deterministic permutation of the task's recorded visual frames.
struct ShuffledFrameControl {
    let seed: UInt32
    private let frames: Batch

    init(frames: Batch, seed: UInt32 = 42) throws {
        guard frames.count >= 2, frames.allSatisfy({ $0.count == 1728 && $0.allSatisfy(\.isFinite) }) else {
            throw RuntimeError.invalid("shuffled control needs at least two valid RGB frames")
        }
        var order = Array(0..<frames.count)
        var rng = ResetStream(seed: seed, round: 0)
        for i in stride(from: order.count - 1, through: 1, by: -1) {
            let j = min(i, Int(rng.uniform() * Double(i + 1)))
            order.swapAt(i, j)
        }
        // Guarantee a derangement-like shift if RNG happened to leave identity order.
        if order == Array(0..<frames.count) {
            order.append(order.removeFirst())
        }
        self.seed = seed
        self.frames = order.map { frames[$0] }
    }

    func frame(at step: Int) -> [Float] {
        frames[abs(step) % frames.count]
    }
}
