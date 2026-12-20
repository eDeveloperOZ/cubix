import Foundation
import MLX
import simd

/// One recorded population. The winning command sequence is a separate file
/// and can come from a different round.
struct TrajectoryRound: Equatable {
    struct Motion: Equatable {
        var displaced = 0
        var peakMM: Float = 0
        var angleChanged = 0
    }

    let passed: Int
    let worlds: Int
    let motion: [Motion]

    init(success: [Float], samples: [Float], targets: Int, channels: Int = 6) throws {
        let n = success.count
        guard n > 0, targets > 0, channels >= 6, success.allSatisfy({ $0 == 0 || $0 == 1 }),
            samples.count / channels / n >= 2 * targets, samples.count.isMultiple(of: channels * targets * n),
            samples.allSatisfy(\.isFinite)
        else { throw RuntimeError.invalid("trajectory round") }

        worlds = n
        passed = success.filter { $0 == 1 }.count
        let stride = channels * targets * n
        func position(_ i: Int) -> SIMD3<Float> { SIMD3(samples[i], samples[i + 1], samples[i + 2]) }
        motion = (0..<targets).map { target in
            var result = Motion()
            for world in 0..<n {
                let start = (world * targets + target) * channels
                let reset = position(start)
                var mm: Float = 0
                var angle: Float = 0
                for i in Swift.stride(from: start + stride, to: samples.count, by: stride) {
                    mm = max(mm, simd_distance(position(i), reset) * 1000)
                    // The probe stores angular error to the goal, not a quaternion.
                    angle = max(angle, abs(samples[i + 4] - samples[start + 4]))
                }
                if mm >= 1 { result.displaced += 1 }
                if angle >= 1 { result.angleChanged += 1 }
                result.peakMM = max(result.peakMM, mm)
            }
            return result
        }
    }

    var guidance: String {
        if passed > 0 {
            return "Replay in Evaluate to check the saved commands from Start."
        }
        if motion.contains(where: { $0.displaced == 0 && $0.angleChanged == 0 }) {
            return
                "Check that the gripper can reach each object in Demonstrate. Record a successful attempt to seed the search."
        }
        return "Check target order, tolerances and hold time in Task. Try a longer episode."
    }
}

extension NativeExperiment {
    func lastTrajectoryRound() throws -> TrajectoryRound? {
        let url = run.appendingPathComponent("Trajectory-Train.safetensors")
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        let (arrays, info) = try loadArraysAndMetadata(url: url)
        let channels = task.objects?.usesRelativeChannels == true ? 7 : 6
        guard info["task"] == run.lastPathComponent, info["scene"] == project.scene,
            info["joints"] == project.names.joined(separator: ","), info["architecture"] == "Trajectory-v1",
            let targets = task.objects?.count, let success = arrays["success"], let samples = arrays["samples"],
            success.dtype == .float32, success.ndim == 1, samples.dtype == .float32,
            samples.shape == [task.horizon + 1, success.size, targets, channels]
        else { throw RuntimeError.invalid("recorded trajectory data") }
        return try TrajectoryRound(
            success: success.asArray(Float.self), samples: samples.asArray(Float.self),
            targets: targets, channels: channels)
    }
}
