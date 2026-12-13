import Foundation
import SteelViewer

extension World {
    // Only point this at a disposable copy. Evaluation writes a fresh result.
    func checkReopen(_ name: String) throws {
        guard let id = UUID(uuidString: name) else { throw RuntimeError.invalid("project id") }
        let directory = projects.appendingPathComponent(id.uuidString)
        try editor.openScene(EditorScene.load(from: directory), from: directory)
        try change("Evaluate")
        guard !policies.isEmpty else { throw RuntimeError.invalid("No restored weights") }
        for name in policies {
            selected = name
            try run("Evaluate", timed: false)
            while running { try tick() }
            print("Reopened", name, status)
            guard step == task.horizon, task.objects != nil || successes == 1 else {
                throw RuntimeError.invalid("reopened evaluation")
            }
        }
    }
}

extension Studio {
    func checkTransfer() throws {
        guard trained && calibrated else { throw RuntimeError.invalid("missing saved tabletop models") }
        for name in ["XY", "Vision"] {
            model = name
            mm = config.validation[1]
            try reset(play: true, timed: false)
            while running { try autoreleasepool { try advance() } }
            guard result?.success == true else { throw RuntimeError.invalid("restored " + name) }
            print("Restored", name, total, message)
            try JSONEncoder().encode(recordedActions).write(
                to: transfer.run.appendingPathComponent(name + "-check.json"))
        }
    }

    func tutorial(wrist: Bool) throws {
        model = "Transfer"
        mm = [215, -46, 215, 75]
        self.wrist = wrist
        try reset(play: true, timed: false)
        if ProcessInfo.processInfo.environment["CUBIX_TUTORIAL_CHECK"] == "1" {
            while running { try advance() }
            guard result?.success == true else { throw RuntimeError.invalid("tutorial transfer") }
            print("Tutorial", total, "frames", message)
            try JSONEncoder().encode(recordedActions).write(
                to: transfer.run.appendingPathComponent("Transfer-check.json"))
        } else {
            try followWrist()
            let timeout = ProcessInfo.processInfo.environment["CUBIX_QUIT_AFTER"].flatMap(Double.init)
            stage.player.isPlaying = true
            if let error = ViewerWindow.run(
                stage: stage, title: "Cubix • MLX", options: WindowOptions(quitAfter: timeout))
            {
                throw ViewerError.load(error)
            }
        }
    }
}

extension World {
    // Exercise the window and the same timer, progress and Stop handlers as the UI.
    func checkJob(_ studio: Studio) throws {
        try editor.addRobot(SceneEditor.importRobot(at: library.arm), name: "SO-101",
                            catalogSource: CatalogRobotAssets.so101.upstreamModel)
        try begin()
        try choose(.joints)
        try change("Demonstrate")
        manual = true
        try run(mode, timed: false)
        while running { try tick() }
        guard episodes == 1 else { throw RuntimeError.invalid("manual recording") }
        try change("Train")
        guard let experiment else { throw RuntimeError.invalid("no experiment") }
        let file = experiment.run.appendingPathComponent("Imitation.safetensors")
        var phase = 0
        var failure: Error?
        var last = 0.0, cancelled = 0.0
        var delays = [Double]()
        let start = ProcessInfo.processInfo.systemUptime
        ViewerWindow.run(title: "Cubix · training check") { window in
            Timer.scheduledTimer(withTimeInterval: 0.01, repeats: true) { timer in
                MainActor.assumeIsolated {
                    do {
                        let now = ProcessInfo.processInfo.systemUptime
                        if let issue = self.issue { throw RuntimeError.invalid(issue) }
                        guard now - start < 60 else { throw RuntimeError.invalid("training timeout") }
                        if self.busy && self.status.contains("/300 updates") {
                            if last > 0 { delays.append((now - last) * 1000) }
                            last = now
                        } else { last = 0 }
                        switch phase {
                        case 0:
                            try self.run("Train")
                            phase = 1
                        case 1:
                            guard self.running else { throw RuntimeError.invalid("missed cancellation") }
                            if last > 0 && delays.count >= 3 {
                                print("Cancelling", self.status)
                                self.stop()
                                cancelled = now
                                phase = 2
                            }
                        case 2 where !self.running:
                            guard !self.busy, !FileManager.default.fileExists(atPath: file.path) else {
                                throw RuntimeError.invalid("partial checkpoint")
                            }
                            print("Stop to idle ms", (now - cancelled) * 1000)
                            try self.run("Train")
                            phase = 3
                        case 3 where !self.running:
                            guard self.selected == "Imitation", FileManager.default.fileExists(atPath: file.path)
                            else { throw RuntimeError.invalid("restart failed") }
                            try self.change("Evaluate")
                            try self.run("Evaluate")
                            phase = 4
                        case 4 where !self.running:
                            guard self.successes == 1, delays.count >= 5 else {
                                throw RuntimeError.invalid("evaluation or event loop failed")
                            }
                            delays.sort()
                            print("Fit heartbeat count, p50/p95/max ms", delays.count, delays[delays.count/2],
                                  delays[Int(ceil(0.95 * Double(delays.count))) - 1], delays.last!)
                            phase = 5
                            timer.invalidate()
                            window.close()
                        default: break
                        }
                    } catch {
                        failure = error
                        timer.invalidate()
                        self.stop()
                        window.close()
                    }
                }
            }
            return WorldView(w: self, s: studio)
        }
        if let failure { throw failure }
        guard phase == 5 else { throw RuntimeError.invalid("incomplete job check") }
    }
}
