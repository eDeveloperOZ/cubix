import CryptoKit
import Foundation
import SteelViewer

extension Workspace {
    func verifyTraining() throws {
        // Two targets, different resets, a return to start and an angle-only change.
        var samples = [Float](repeating: 0, count: 3 * 2 * 2 * 6)
        for frame in 0..<3 { samples[24 * frame + 12] = 0.3 }
        samples[24] = 0.004
        samples[24 + 18 + 4] = 5
        let test = try TrajectoryRound(success: [1, 0], samples: samples, targets: 2)
        guard test.motion.map(\.displaced) == [1, 0], test.motion.map(\.angleChanged) == [0, 1],
            test.passed == 1, abs(test.motion[0].peakMM - 4) < 0.001,
            (try? TrajectoryRound(success: [0, 0], samples: Array(samples.dropLast()), targets: 2)) == nil
        else { throw ViewerError.load("Motion summary") }

        template()
        let w = world
        try switchMode("Task")
        guard let cube = w.movable.first(where: { $0.boxSize != nil }), let url = location else {
            throw ViewerError.load("Missing training fixture")
        }
        try w.choose(.objects)
        w.worlds = 2
        w.rounds = 2
        w.task.horizon = 30
        w.task.hold = 6
        for control in [false, true] {
            try switchMode("Task")
            var goal = ObjectGoal(cube)
            goal.matchRotation = false
            // Unreachable height followed by a positive control already at the goal.
            if !control { goal.position.z += 0.8 }
            try w.setObject(goal)
            try switchMode("Train")
            guard let experiment = w.experiment, try experiment.lastTrajectoryRound() == nil else {
                throw ViewerError.load("Stale search round")
            }
            try w.run("Train", timed: false)
            while w.running { try w.tick() }
            guard let round = try experiment.lastTrajectoryRound() else { throw ViewerError.load("No training result") }
            print("Control", control, "worlds", round.worlds, "success", round.passed, "motion", round.motion)
            guard round.worlds == 2, round.passed == w.successes, (round.passed > 0) == control,
                w.policies.contains("Trajectory"), round.motion[0].displaced == 0
            else { throw ViewerError.load("Incorrect training result") }
            if !control {
                try load(url)
                w.worlds = 4
                try switchMode("Train")
                guard try w.experiment?.lastTrajectoryRound() == round else { throw ViewerError.load("Reopened round") }
                w.worlds = 2
            }
        }
        guard let run = w.experiment?.run else { throw ViewerError.load("Missing trajectory run") }
        try switchMode("Build")
        var pose = PropPose(cube)
        pose.millimeters.x -= 35
        try w.editProp(cube.id, pose: pose)
        try switchMode("Task")
        guard w.task.objects?.isEmpty == true else { throw ViewerError.load("Expected empty draft") }
        w.task.instruction = "Unfinished goal"
        try switchMode("Evaluate")
        guard let record = records.first(where: { $0.run.path == run.path && $0.method == "Trajectory" }),
            let other = records.first(where: { $0.run.path != run.path })
        else {
            throw ViewerError.load("Missing trajectory history")
        }
        let source = try snapshotFiles(record.scene)
        for current in [false, true] {
            try inspect(record, currentLayout: current)
            guard w.experiment?.run.path != run.path, w.task.objects?.first?.position == cube.position,
                w.selected == "Trajectory"
            else { throw ViewerError.load("Wrong experiment") }
            try w.run("Evaluate", timed: false)
            while w.running { try w.tick() }
            print(current ? "Current" : "Original", w.status)
        }
        guard comparison[.original]?.success == true, comparison[.current]?.success == false else {
            throw ViewerError.load("Expected different outcomes from identical commands")
        }
        do {
            try fork(base.appendingPathComponent("Invalid copy"))
            throw RuntimeError.invalid("Allowed fork of mixed scene")
        } catch is ViewerError {}
        try inspect(other)
        guard comparison.isEmpty else { throw ViewerError.load("Mixed checkpoints") }
        returnToCurrent()
        guard w.task.instruction == "Unfinished goal", w.task.objects?.isEmpty == true, w.policies.isEmpty,
            try snapshotFiles(record.scene) == source
        else { throw ViewerError.load("Draft or source changed") }
        do {
            try switchMode("Train")
            throw RuntimeError.invalid("Trained an empty draft")
        } catch is ViewerError {}
    }
}

// Include all artifacts, so even creating a new evaluation file in the
// original scene, or rewriting the same task bytes, fails the check.
func snapshotFiles(_ directory: URL) throws -> [URL: String] {
    let keys: Set<URLResourceKey> = [.isRegularFileKey, .contentModificationDateKey]
    guard let files = FileManager.default.enumerator(at: directory, includingPropertiesForKeys: Array(keys))
    else { throw ViewerError.load("Cannot enumerate test scene") }
    var snapshot = [URL: String]()
    for case let file as URL in files {
        let info = try file.resourceValues(forKeys: keys)
        if info.isRegularFile == true, let date = info.contentModificationDate {
            let digest = try SHA256.hash(data: Data(contentsOf: file))
            snapshot[file] = "\(date.timeIntervalSince1970) \(digest)"
        }
    }
    return snapshot
}
