import Foundation
import SteelViewer

extension Studio {
    func transferRequest(_ op: String) throws -> Reply {
        let model = self.model
        let learner = transfer
        switch op {
        case "train", "calibrate":
            try learner.train()
            if op == "calibrate" { try learner.calibrate() }
            return Reply(message: "Fitted 25 layouts · MLX Swift")
        case "plan", "retarget":
            if model == "Transfer" {
                let url = learner.run.appendingPathComponent("transfer.safetensors")
                return Reply(action: try learner.tutorial(url, fps: config.fps))
            }
            if model == "Demo" {
                return Reply(
                    action: Transfer.interpolate(
                        learner.grid[demo].q, times: learner.schedule.times, fps: config.fps))
            }
            let point = op == "retarget" ? planned : mm
            return Reply(action: try learner.plan(point, visual: model == "Vision", fps: config.fps))
        case "testVision":
            let truth = config.validation
            let predicted = try learner.validation.map(learner.estimate)
            let errors = zip(truth, predicted).map { p, xy in hypot(Float(p[0]) - xy[0], Float(p[1]) - xy[1]) }
            guard predicted.count == truth.count else { throw RuntimeError.invalid("validation count") }
            let report: [String: Any] = ["mm": truth, "predicted": predicted, "errors": errors]
            try JSONSerialization.data(withJSONObject: report).write(
                to: learner.run.appendingPathComponent("vision-results.json"), options: .atomic)
            return Reply(message: "Wrist localization · mean \(errors.reduce(0,+)/Float(errors.count)) mm")
        default: throw RuntimeError.invalid(op)
        }
    }

    func transferResult(xyz: [Batch], flags: [[Bool]]) throws -> Reply {
        let schedule = transfer.schedule
        guard let index = schedule.phases.firstIndex(of: "Release"), index > 0 else {
            throw RuntimeError.invalid("release")
        }
        let release = Int(ceil(schedule.times[index - 1] * Double(config.fps)))
        let tail = Int(ceil(config.settle_s * Double(config.fps)))
        var stable = flags.count - tail > release
        var above = false
        var consecutive = 0
        var best = 0
        var peak: Float = -.infinity
        for (i, f) in flags.enumerated() {
            let a = xyz[i + 1][0]
            let b = xyz[i + 1][1]
            let h = a[2] - xyz[0][0][2]
            let z = a[2] - b[2]
            let distance = hypot(a[0] - b[0], a[1] - b[1])
            let held = f[0] && f[1] && !f[2] && !f[3]
            consecutive = held && h >= Float(config.lift_m) ? consecutive + 1 : 0
            best = max(best, consecutive)
            peak = max(peak, h)
            if i == release { above = held && distance < 0.023 && z > 0.044 }
            if i >= flags.count - tail {
                stable =
                    stable && distance < 0.023 && abs(z - 0.020) < 0.007 && f[3] && f[4] && !f[0] && !f[1] && !f[2]
            }
        }
        let success = above && stable && best >= Int(ceil(config.hold_s * Double(config.fps)))
        return Reply(
            success: success, above_bowl_at_release: above, settled: stable,
            peak_mm: (Double(peak) * 100000).rounded() / 100, bilateral_frames: best)
    }
}
