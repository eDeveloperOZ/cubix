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
    func tutorial(wrist: Bool) throws {
        model = "Transfer"
        mm = [215, -46, 215, 75]
        self.wrist = wrist
        try reset(play: true, timed: false)
        if ProcessInfo.processInfo.environment["CUBIX_TUTORIAL_CHECK"] == "1" {
            while running { try advance() }
            guard result?.success == true else { throw RuntimeError.invalid("tutorial transfer") }
            print("Tutorial", total, "frames", message)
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
