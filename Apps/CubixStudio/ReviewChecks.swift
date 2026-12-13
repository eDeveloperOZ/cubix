import AVKit
import AppKit
import SteelViewer

extension Workspace {
    func prepareReviewWindow(_ mode: String) throws {
        let root = base.appendingPathComponent("Wrist")
        try load(root)
        let rows = try RecordedEpisode.list(root, versions: index.versions)
        guard rows.count == 1, let row = rows.first, row.movie != nil else {
            throw ViewerError.load("Expected one project recording")
        }
        let data = try row.details()
        guard data.frames == 60, data.manual == false, data.passed == true,
            data.camera?.hasPrefix("wrist_") == true
        else { throw ViewerError.load("Wrong episode details") }
        if mode == "watchWindow" {
            try switchMode("Demonstrate")
            guard world.task.objects?.isEmpty == true else { throw ViewerError.load("Expected empty draft") }
        } else {
            try switchMode("Evaluate")
            guard let model = records.first(where: { $0.method == "RGB" }) else {
                throw ViewerError.load("Missing RGB")
            }
            try inspect(model)
            try world.run("Evaluate", timed: false)
            while world.running { try world.tick() }
            try inspect(model, currentLayout: true)
        }
    }

    // All input goes directly to the disposable window. No global keyboard events.
    func exerciseReview(_ window: NSWindow, mode: String) {
        Task { @MainActor in
            defer { window.close() }
            do {
                let watch = mode == "watchWindow"
                let title = watch ? "Watch recording" : "Play policy"
                @MainActor func findButton(_ view: NSView) -> NSButton? {
                    if let button = view as? NSButton, button.title == title { return button }
                    for child in view.subviews {
                        if let button = findButton(child) { return button }
                    }
                    return nil
                }
                try await Task.sleep(for: .seconds(1))
                if watch {
                    capture(window, name: "recordings", delay: 0.05)
                    try await Task.sleep(for: .seconds(1))
                }
                guard let content = window.contentView, let button = findButton(content), button.isEnabled else {
                    throw ViewerError.load("Playback button unavailable")
                }
                button.performClick(nil)
                if watch {
                    try await Task.sleep(for: .seconds(0.65))
                    guard let sheet = window.attachedSheet, !world.running else {
                        throw ViewerError.load("Recording sheet missing")
                    }
                    capture(sheet, name: "video", delay: 0.05)
                    try await Task.sleep(for: .seconds(1.3))
                    @MainActor func findPlayer(_ view: NSView) -> AVPlayer? {
                        if let v = view as? AVPlayerView { return v.player }
                        for child in view.subviews {
                            if let player = findPlayer(child) { return player }
                        }
                        return nil
                    }
                    guard let content = sheet.contentView, let player = findPlayer(content),
                          player.currentTime().seconds > 0.1, !world.running, world.step == 0
                    else { throw ViewerError.load("Saved movie did not advance independently") }
                    print("Movie seconds", player.currentTime().seconds)
                    window.endSheet(sheet)
                } else {
                    for _ in 0..<300 {
                        if comparison.count == 2 || world.issue != nil { break }
                        try await Task.sleep(for: .seconds(0.1))
                    }
                    guard comparison.count == 2 else { throw ViewerError.load(world.issue ?? "No comparison") }
                    capture(window, name: "compare", delay: 0.2)
                    try await Task.sleep(for: .seconds(1.6))
                }
                try Data("passed".utf8).write(to: base.appendingPathComponent(mode + "-ok"))
                print(mode, "passed")
            } catch { print(mode, error) }
        }
    }

    func verifyNoVideo() throws {
        template()
        try switchMode("Task")
        try world.choose(.joints)
        try switchMode("Demonstrate")
        guard let root = location, try RecordedEpisode.list(root, versions: index.versions).isEmpty else {
            throw ViewerError.load("Expected empty episode history")
        }
        world.manual = true
        try world.run("Demonstrate", timed: false)
        while world.running { try world.tick() }
        let rows = try RecordedEpisode.list(root, versions: index.versions)
        guard rows.count == 1, let row = rows.first, row.movie == nil else {
            throw ViewerError.load("Unexpected video")
        }
        let details = try row.details()
        guard details.camera == nil, details.manual == true, details.passed == (world.successes == 1),
            details.frames == world.task.horizon
        else { throw ViewerError.load("Incorrect joint-only details") }
        print("Empty project and manual recording without video passed", details.length)
    }
}
