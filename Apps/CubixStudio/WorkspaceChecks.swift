import AppKit
import ScreenCaptureKit
import SteelViewer

extension Workspace {
    func capture(_ window: NSWindow, name: String, delay: Double = 2) {
        guard #available(macOS 14.4, *) else { return }
        Task { @MainActor in
            do {
                try await Task.sleep(for: .seconds(delay))
                let content = try await SCShareableContent.currentProcess
                guard let target = content.windows.first(where: { $0.windowID == window.windowNumber }) else {
                    print("No window")
                    return
                }
                let config = SCStreamConfiguration()
                config.width = Int(target.frame.width)
                config.height = Int(target.frame.height)
                config.showsCursor = false
                config.ignoreShadowsSingleWindow = true
                let image = try await SCScreenshotManager.captureImage(
                    contentFilter: SCContentFilter(desktopIndependentWindow: target), configuration: config)
                let data = NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:])
                try data?.write(to: base.appendingPathComponent(name + ".png"))
            } catch { print(error) }
        }
    }
}

extension Workspace {
    func checkWorkspace(_ command: String) throws -> Bool {
        let project = base.appendingPathComponent("Reach")
        let copy = base.appendingPathComponent("Independent")
        func check(_ passed: Bool, _ message: String) throws {
            guard passed else { throw ViewerError.load(message) }
        }
        func episode() throws {
            try world.run(world.mode, timed: false)
            while world.running { try world.tick() }
            print(world.status)
        }
        guard CommandLine.arguments.contains("--run"),
            FileManager.default.fileExists(atPath: base.appendingPathComponent(".workspace-test").path)
        else { throw ViewerError.load("Use tests/workspace.sh with a disposable run folder") }
        switch command {
        case "actGrid":
            try runFrozenGrid()
            return true
        case "visualBenchmark":
            try runVisualBenchmark()
            return true
        case "layout", "layoutScreen":
            try load(project)
            guard let bowl = editor.scene.entities.first(where: { $0.receptacle }) else {
                throw ViewerError.load("Missing bowl")
            }
            editor.select(bowl.id)
            try editor.configureSelection(position: bowl.position + SIMD3(0.025, 0, 0),
                                          rotation: bowl.rotationDegrees, fixed: bowl.fixedBase, size: nil)
            let current = editor.scene
            try switchMode("Evaluate")
            try check(world.mode == "Evaluate" && world.issue == nil && world.policies.isEmpty, "Blocked by draft")
            guard let scene = world.project else { throw ViewerError.load("Missing current layout") }
            try check(!FileManager.default.fileExists(atPath: scene.appendingPathComponent("experiments").path),
                      "Empty draft created an experiment")
            guard let record = records.first, let movedBowl = current.entity(bowl.id) else {
                throw ViewerError.load("Missing model or bowl")
            }
            let source = try snapshotFiles(record.scene)
            try inspect(record, currentLayout: true)
            try check(testingCurrentLayout && world.scene.entity(bowl.id)?.position == movedBowl.position, "Wrong layout")
            if command == "layoutScreen" { return false }
            try episode()
            try check(world.scene.entity(bowl.id)?.position == movedBowl.position, "Playback reset the layout")
            try check(comparison[.current]?.reward.isFinite == true && comparison[.original] == nil, "Missing current score")
            try inspect(record)
            try check(!testingCurrentLayout && world.scene.entity(bowl.id)?.position != movedBowl.position, "Original lost")
            try episode()
            try check(comparison.count == 2 && comparison[.original]?.reward.isFinite == true, "Missing comparison")
            returnToCurrent()
            try check(comparison.isEmpty, "Leaked scores into the next review")
            try check(world.issue == nil && editor.scene.entity(bowl.id)?.position == movedBowl.position, "Return lost edit")
            try check(snapshotFiles(record.scene) == source,
                      "Layout test modified training artifacts")
            var incompatible = current
            _ = incompatible.addCube()
            do {
                _ = try current.applyingStartPoses(from: incompatible)
                throw RuntimeError.invalid("Accepted incompatible scene")
            } catch is ViewerError {}
            print("Current and original layouts, empty draft, replay and compatibility checks passed")
        case "watchWindow", "compareWindow":
            try prepareReviewWindow(command)
            return false
        case "noVideo":
            try verifyNoVideo()
            return true
        case "rgbPair", "placementPair", "actPair":
            try verifyPair(rgb: command != "placementPair", act: command == "actPair")
            return true
        case "visualPlacement":
            try verifyVisualPlacement()
            return true
        case "training":
            try verifyTraining()
            return true
        case "typing":
            template()
            try switchMode("Task")
            try world.showTarget(true)
            try world.selectGoal(world.cubes.first?.id)
            return false
        case "geometry","legacyGeometry","goalUI","prop","cameraUI":
            try verifyPoseEditing(command)
            return command == "geometry" || command == "legacyGeometry"
        case "cameras":
            try verifyCameras()
            return true
        case "templatePlacements","cavity","rimFeedback":
            try checkTemplatePlacements(command)
            return command == "templatePlacements"
        case "starts":
            try verifyStart()
            return true
        case "templateClick", "emptyClick":
            return false
        case "repair":
            let source = base.appendingPathComponent("Existing")
            let saved = try snapshotFiles(source)
            try load(source)
            guard let record = records.first, editor.startIssue != nil else { throw ViewerError.load("Missing invalid archive") }
            for current in [true,false] {
                do {
                    try inspect(record,currentLayout:current)
                    throw RuntimeError.invalid("Invalid replay")
                } catch let error as StartGeometry.Conflict {
                    try check(error.description.contains("intersects"),"Unexpected archive error")
                }
            }
            repairCopy(record)
            guard location != source, let arm = editor.scene.entities.first(where: { $0.kind == .robot }) else {
                throw ViewerError.load("Could not copy archive")
            }
            editor.select(arm.id)
            try editor.configureSelection(position:SIMD3(0,0,0.3),rotation:.zero,fixed:true,size:nil)
            try persist()
            guard let location else { throw ViewerError.load("Missing repair") }
            try load(location)
            try check(editor.startIssue == nil && index.versions.count == 2 && !records.isEmpty,"Lost history")
            try switchMode("Task")
            try check(try snapshotFiles(source) == saved,"Original archive changed")
            print("Archived original and current start blocked. Repair copy reopened with history and valid Task.")
            return true
        case "warning":
            try load(base.appendingPathComponent("Existing"))
            guard let issue = editor.startIssue else { throw ViewerError.load("Expected a Start warning") }
            print("Blocked:",issue)
            return false
        case "screen":
            template()
            guard editor.startIssue == nil, editor.scene.entities.count == 4 else {
                throw ViewerError.load(world.issue ?? editor.startIssue ?? "Invalid template")
            }
            return false
        case "ui":
            template()
            try persist(to: project)
            return false
        case "motion":
            try check(LaunchMotion.choose(first: true, reduce: true, check: false) == nil, "Reduce motion")
            try check(LaunchMotion.choose(first: false, reduce: true, check: false) == nil, "Reduced quick")
            try check(LaunchMotion.choose(first: true, reduce: false, check: true) == nil, "Headless check")
            try check(LaunchMotion.choose(first: true, reduce: false, check: false) == .first, "First launch")
            try check(LaunchMotion.choose(first: false, reduce: false, check: false) == .quick, "Quick launch")
            try check(LaunchMotion.first.duration == 4.8 && LaunchMotion.quick.duration == 1.05, "Duration")
            for i in 0..<5 {
                let a = LaunchMotion.first.piece(i, 4.7)
                let b = LaunchMotion.quick.piece(i, 1.0)
                try check(abs(a.point.x - b.point.x) < 0.001 && abs(a.point.y - b.point.y) < 0.001, "Logo mismatch")
                try check(a.label == 0 && b.label == 0 && LaunchMotion.first.piece(i, 1.3).label == 1, "Labels")
            }
            print("Launch timing, labels, Reduce Motion and test bypass passed")
            return true
        case "create":
            try check(editor.scene.isEmpty, "Expected a new project")
            template()
            try check(editor.selectedID == nil, "Template armed a placement")
            editor.select(editor.scene.entities.first { $0.kind == .robot }?.id)
            let selected = editor.selectedID
            try check(selected != nil && dirty, "Template selection")
            play()
            previewOff()
            try check(editor.selectedID == selected, "Selection lost after preview")
            try persist(to: project)
            observer = "wrist_" + selected!.uuidString
            try switchMode("Task")
            try check(world.cameraID == observer && editor.selectedID == selected, "Task lost wrist or selection")
            try world.choose(.joints)
            world.task.instruction = "Reach and hold the target angles"
            try switchMode("Demonstrate")
            try episode()
            try check(world.episodes == 1, "Recording missing")
            try switchMode("Train")
            world.method = "Imitation"
            try episode()
            try persist()
            try check(records.count == 1 && records[0].demos == 1, "Missing model or demonstration")
            print("Workspace saved", records[0].subtitle)
        case "reopen", "evaluate":
            try check(recent.first?.path == project.path || command == "evaluate", "Missing recent project")
            try load(project)
            try switchMode("Evaluate")
            if command == "evaluate" {
                if let record = records.first { try inspect(record) }
                return false
            }
            try check(world.policies.contains("Imitation") && world.episodes == 1, "Reopen lost model or recording")
            try episode()
            try switchMode("Task")
            let initial = world.task.instruction
            let revised = "Move the joints to the same angles and hold"
            world.task.instruction = revised
            try check(dirty, "Missing dirty state")
            try switchMode("Evaluate")
            try check(world.policies.isEmpty && records.count == 1, "Incompatible policy became active or disappeared")
            let record = records[0]
            let weights = try Data(contentsOf: record.weight)
            let task = record.scene.appendingPathComponent("cubix-task.json")
            let current = try Data(contentsOf: task)
            try inspect(record)
            try check(original != nil && world.task.instruction == initial, "Wrong restored instruction")
            try episode()
            do {
                try persist()
                throw RuntimeError.invalid("Allowed save on original")
            } catch is ViewerError {}
            returnToCurrent()
            try check(world.issue == nil && world.task.instruction == revised, "Return lost revision")
            try inspect(record)
            try fork(copy)
            try check(original == nil && location == copy && world.task.instruction == initial, "Invalid working copy")
            try switchMode("Build")
            try editor.addObject(EditorCatalog.cube)
            try persist()
            try check(index.versions.count == 2 && records.count == 1, "Scene change lost model")
            try check(
                Data(contentsOf: task) == current && Data(contentsOf: record.weight) == weights,
                "Original was overwritten")
            try load(record.scene)
            try check(location != project && records.count == 1, "Legacy project was not copied")
            try check(Data(contentsOf: task) == current, "Legacy import changed source")
            try switchMode("Task")
            let before = world.project!.appendingPathComponent("cubix-task.json")
            let saved = try Data(contentsOf: before)
            world.task.instruction = "Independent instruction"
            try persist(to: base.appendingPathComponent("Named"))
            try check(
                Data(contentsOf: before) == saved && world.task.instruction == "Independent instruction",
                "Save As modified source")
            try check(records.count == 1, "Save As lost history")
            // Mislabel an otherwise valid checkpoint in a disposable copy.
            guard let run = world.experiment?.run else { throw ViewerError.load("Missing configured task") }
            let alien = run.appendingPathComponent("Imitation.safetensors")
            try FileManager.default.copyItem(at: record.weight, to: alien)
            do {
                _ = try world.experiment!.load("Imitation")
                throw ViewerError.load("Accepted mismatched weights")
            } catch let error as RuntimeError { print("Mismatched identity rejected", error) }
            try FileManager.default.removeItem(at: alien)
            try inspect(records[0])
            do {
                try fork(location!.appendingPathComponent("nested"))
                throw RuntimeError.invalid("Nested copy")
            } catch is ViewerError {}
            try check(original != nil, "Original closed unexpectedly")
            print("Workspace reopen, replay, reword, review, fork, scene revision and legacy import passed")
        default: return false
        }
        return true
    }
}

extension Workspace {
    // Drive the application's own menu routing without posting global events.
    func exerciseUI(_ window: NSWindow) {
        Task { @MainActor in
            do {
                @MainActor func key(_ character: String, _ code: UInt16) throws {
                    guard
                        let event = NSEvent.keyEvent(
                            with: .keyDown, location: .zero, modifierFlags: .command,
                            timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: window.windowNumber,
                            context: nil,
                            characters: character, charactersIgnoringModifiers: character, isARepeat: false,
                            keyCode: code),
                        NSApp.mainMenu?.performKeyEquivalent(with: event) == true
                    else {
                        throw ViewerError.load("Missing menu shortcut " + character)
                    }
                }
                try await Task.sleep(for: .seconds(1))
                try key("s", 1)
                for (index, mode) in StudioMode.allCases.enumerated() {
                    try key(String(index + 1), UInt16(18 + index + (index == 4 ? 1 : 0)))
                    guard world.mode == mode.rawValue, world.issue == nil else {
                        throw ViewerError.load(world.issue ?? "Navigation failed")
                    }
                    if index == 1 { try world.choose(.joints) }
                    try await Task.sleep(for: .seconds(0.6))
                }
                try key("1", 18)
                try key("n", 45)
                guard editor.scene.isEmpty, location == nil else { throw ViewerError.load("New project failed") }
                try Data("passed".utf8).write(to: base.appendingPathComponent("ui-ok"))
                print("Project and workspace menu shortcuts passed")
            } catch { print("Menu check failed", error) }
            window.close()
        }
    }

    func exerciseMotion(_ command: String) {
        Task { @MainActor in
            let panel = LaunchPanel(command == "tour" ? .first : .quick)
            defer { panel.finish() }
            capture(panel, name: command, delay: command == "tour" ? 1.25 : 0.62)
            if command == "tour" { capture(panel, name: "mark", delay: 4.2) }
            try? await Task.sleep(for: .seconds(command == "tour" ? 5.0 : 1.25))
            if !panel.isVisible { print("Launch animation finished", command) }
        }
    }
}
