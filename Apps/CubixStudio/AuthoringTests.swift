import AppKit
import Foundation
import SteelViewer
import SteelViewerRender
import simd

extension Workspace {
    func verifyCameras() throws {
        template()
        let studio = world
        guard let robot = editor.scene.entities.first(where: { $0.kind == .robot }) else {
            throw ViewerError.load("No arm")
        }
        let wrist = "wrist_" + robot.id.uuidString
        try addFixedCamera()
        let initial = studio.bookmarks[0]
        let eye = SIMD3<Float>(0.43, -0.62, 0.68)
        try configureCamera(initial, name: "Bench", eye: eye, target: SIMD3(0.2, 0, 0.32), fov: 47)
        let fixed = studio.bookmarks.last!
        editor.select(robot.id)
        try setBuildView(wrist)
        guard let lens = buildViews.first(where: { $0.id == wrist })?.wrist else { throw ViewerError.load("No lens") }
        let start = try lens.pose(editor.displayedPoses)
        let capture = HeadlessCapture(stage: editor.stage, width: 760, height: 428)
        try capture.writePNG(to: base.appendingPathComponent("before.png"))
        try editor.configureSelection(
            position: robot.position + SIMD3(-0.1, 0.04, 0), rotation: .zero, fixed: true, size: nil)
        let moved = try lens.pose(editor.displayedPoses)
        let shift = moved.position - start.position
        guard simd_distance(shift, SIMD3(-0.1, 0.04, 0)) < 0.00001 else { throw ViewerError.load("Wrong translation") }
        try capture.writePNG(to: base.appendingPathComponent("moved.png"))
        try editor.rotateSelection(to: SIMD3(0, 0, -25))
        let turned = try lens.pose(editor.displayedPoses)
        let angle = 2 * acos(min(1, abs(simd_dot(turned.rotation.vector, moved.rotation.vector)))) * 180 / Float.pi
        guard abs(angle - 25) < 0.01 else { throw ViewerError.load("Wrong wrist orientation") }
        try capture.writePNG(to: base.appendingPathComponent("turned.png"))
        print("Wrist displacement (mm)", shift * 1000, "rotation", angle)
        play()
        try refreshBuildViews()
        editor.stage.player.advance(wallSeconds: 0)
        editor.stage.beforeFrame?()
        guard editor.preview != nil, editor.stage.player.renderScene.shownPoses != nil else {
            throw ViewerError.load("Missing live poses")
        }
        previewOff()
        try refreshBuildViews()
        guard observer == wrist, simd_distance(try lens.pose(editor.displayedPoses).position, turned.position) < 0.0001
        else {
            throw ViewerError.load("Play/stop changed wrist")
        }
        try setBuildView(fixed.id)
        try editor.configureSelection(position: robot.position, rotation: .zero, fixed: true, size: nil)
        editor.stage.beforeFrame?()
        let fixedError = simd_distance(OrbitCamera(renderer: editor.stage.renderer).orbit.eye, eye)
        guard fixedError < 0.00001 else { throw ViewerError.load("Fixed camera moved") }
        print("Fixed eye error (mm)", fixedError * 1000)
        let saved = base.appendingPathComponent("Camera scene")
        try persist(to: saved)
        try load(saved)
        try refreshBuildViews()
        guard observer == fixed.id, studio.bookmarks.last?.name == "Bench" else {
            throw ViewerError.load("Camera reopen")
        }
        try switchMode("Task")
        try studio.choose(.joints)
        studio.task.observation = wrist
        try switchMode("Demonstrate")
        try studio.run("Demonstrate", timed: false)
        guard studio.feed == wrist && studio.cameraID == fixed.id else {
            throw ViewerError.load("Observer replaced input")
        }
        try studio.selectCamera("scene")
        while studio.running { try studio.tick() }
        try switchMode("Train")
        guard studio.task.observation == wrist && studio.feed == wrist else { throw ViewerError.load("Input changed") }
        try switchMode("Build")
        try load(saved)
        try switchMode("Task")
        guard studio.task.observation == wrist && studio.episodes == 1 else {
            throw ViewerError.load("Missing RGB episode")
        }
        print("Wrist RGB episode, independent observer, Train and saved task passed")
    }
}

extension Workspace {
    func verifyPoseEditing(_ mode: String) throws {
        let legacy = mode == "legacyGeometry"
        let fixture = base.appendingPathComponent("Legacy")
        let before = legacy ? try snapshotFiles(fixture) : [:]
        if legacy { try load(fixture) } else { template() }
        let profile = editor.scene.contactSummary
        print("Contacts", profile)
        guard profile.contains(legacy ? "4 shapes" : "20 shapes"), profile.contains(legacy ? "3.4 mm" : "3.8 mm") else {
            throw ViewerError.load("Unexpected contact assets")
        }
        let w = world
        guard let cube = editor.scene.entities.first(where: { $0.boxSize != nil }),
            let bowl = editor.scene.entities.first(where: { $0.receptacle })
        else {
            throw ViewerError.load("Missing objects")
        }
        func assertPose(_ flag: Bool, _ what: String) throws { if !flag { throw ViewerError.load(what) } }
        func reject(_ what: String, _ method: () throws -> Void) throws {
            do { try method() } catch let error as StartGeometry.Conflict {
                guard String(describing: error).contains("intersects") else { throw error }
                print("Rejected", what, error)
                return
            }
            throw ViewerError.load("Accepted penetration: " + what)
        }
        var pose = PropPose(cube)
        pose.millimeters = try PoseInspector.values(["180", "-46", "300"])
        try w.editProp(cube.id, pose: pose)
        let authored = editor.scene.entity(cube.id)!
        let expected = SIMD3<Double>(0.18, -0.046, 0.30)
        try assertPose(simd_distance(authored.position, expected) < 1e-8, "Build numeric origin")
        try assertPose(simd_distance(PropPose(authored).millimeters, pose.millimeters) < 1e-6, "Build field round trip")
        print("Build world pivot (mm)", authored.position * 1000)
        let x = bowl.position.x
        let y = bowl.position.y
        pose.millimeters = SIMD3(180, -46, 290)
        try reject("Build table") { try w.editProp(cube.id, pose: pose) }
        pose.millimeters = SIMD3(x * 1000 + 35, y * 1000, 310)
        try reject("Build bowl wall") { try w.editProp(cube.id, pose: pose) }
        try assertPose(editor.scene.entity(cube.id)!.position == expected, "Rejected edit moved cube")
        if mode == "prop" { return }
        let buildOffset = editor.stage.player.renderScene.worldOffsets[0]
        let down = SIMD3<Float>(0, 0, -1)
        let rimEye = SIMD3<Float>(Float(x + 0.034), Float(y), 0.41) + buildOffset
        try reject("Build click on rim") {
            try w.clickProp(PointerRay(origin: rimEye, direction: down, eye: rimEye, forward: down))
        }
        let insideEye = SIMD3<Float>(Float(x), Float(y), 0.41) + buildOffset
        try w.clickProp(PointerRay(origin: insideEye, direction: down, eye: insideEye, forward: down))
        try assertPose(abs(editor.scene.entity(cube.id)!.position.z - 0.3052) < 0.0001, "Build interior height")
        try w.editProp(cube.id, pose: PropPose(authored))
        if mode == "cameraUI" {
            try refreshBuildViews()
            try addFixedCamera()
            try configureCamera(
                w.bookmarks[0], name: "Bench", eye: SIMD3(-0.19, -0.13, 0.52), target: SIMD3(0.22, 0, 0.31), fov: 45)
            return
        }
        try w.editProp(cube.id, pose: PropPose(cube))
        try switchMode("Task")
        try w.showTarget(true)
        guard let offset = w.stage?.player.renderScene.worldOffsets.first else {
            throw ViewerError.load("Missing scene")
        }
        func ray(_ x: Double, _ y: Double) -> PointerRay {
            let eye = SIMD3<Float>(Float(x), Float(y), 0.41) + offset
            return PointerRay(origin: eye, direction: SIMD3(0, 0, -1), eye: eye, forward: SIMD3(0, 0, -1))
        }
        try w.clickProp(ray(cube.position.x, cube.position.y))
        try assertPose(w.goalSelection == cube.id, "Click selection failed")
        try w.clickProp(ray(cube.position.x, cube.position.y))
        try assertPose(w.goalSelection == nil, "Click did not cancel")
        try w.selectGoal(cube.id)
        pose = PropPose(cube)
        pose.millimeters = try PoseInspector.values(["180", "-46", "300"])
        try w.editProp(cube.id, pose: pose)
        let placed = try w.goalScene().entity(cube.id)!
        let body = w.session!.bodyPoses()
        let slot = w.scene.entities.prefix { $0.id != cube.id }.reduce(0) { $0 + $1.model.bodies.count }
        let center = body[w.session!.content.solverBodyOfDescriptionBody[slot]].position
        try assertPose(
            simd_distance(placed.position, expected) < 1e-8 && simd_distance(center, SIMD3(0.18, -0.046, 0.315)) < 1e-5,
            "Goal simulation origin")
        print("Goal world pivot (mm)", placed.position * 1000, "body center", center * 1000)
        try assertPose(
            w.scene.entity(cube.id)!.position == cube.position
                && editor.scene.entity(cube.id)!.position == cube.position, "Start changed")
        pose.millimeters.z = 295
        try reject("Goal table") { try w.editProp(cube.id, pose: pose) }
        pose.millimeters = SIMD3(x * 1000 + 34, y * 1000, 310)
        try reject("Goal bowl wall") { try w.editProp(cube.id, pose: pose) }
        try reject("Click on rim") { try w.clickProp(ray(x + 0.034, y)) }
        try w.clickProp(ray(x, y))
        let inside = try w.goalScene().entity(cube.id)!
        try assertPose(abs(inside.position.z - 0.3052) < 0.0001, "Wrong inner height")
        print("Legal hollow bowl", inside.position * 1000)
        func shot(_ name: String) throws {
            guard let stage = w.stage else { throw ViewerError.load("No goal stage") }
            try HeadlessCapture(stage: stage, width: 880, height: 566).writePNG(
                to: base.appendingPathComponent(name + ".png"))
        }
        try shot("inside")
        try w.setObject(w.task.objects![0], remove: true)
        try w.clickProp(ray(x, y))
        try assertPose(w.goalSelection == bowl.id, "Could not select bowl")
        var rotated = PropPose(bowl)
        rotated.angles = SIMD3(180, 0, 0)
        try w.editProp(bowl.id, pose: rotated)
        try w.selectGoal(nil)
        try w.clickProp(ray(cube.position.x, cube.position.y))
        try w.clickProp(ray(x, y))
        let goal = try w.goalScene()
        let top = goal.entity(cube.id)!
        try assertPose(
            w.task.objects?.map(\.id) == [bowl.id, cube.id] && top.position.z > 0.338 && top.position.z < 0.345,
            "Stack geometry/order")
        try w.moveTarget(cube.id, by: -1)
        try assertPose(w.task.objects?.first?.id == cube.id, "Ordering")
        try w.moveTarget(cube.id, by: 1)
        try shot("stack")
        try w.showTarget(false)
        try shot("start")
        try assertPose(
            w.scene.entity(bowl.id)!.rotationDegrees == .zero && w.scene.entity(cube.id)!.position == cube.position,
            "Start changed after stacking")
        try w.showTarget(true)
        print("Stack on rotated bowl (mm)", top.position * 1000, "Start preserved")
        try w.selectGoal(cube.id)
        if legacy {
            guard try snapshotFiles(fixture) == before, editor.scene.contactSummary == profile else {
                throw ViewerError.load("Legacy assets changed")
            }
        }
        var altered = w.scene.entities
        let b = altered.firstIndex(where: { $0.id == bowl.id })!
        let j = altered[b].model.shapes.firstIndex(where: { $0.name == "bowl_wall_0" })!
        altered[b].model.shapes[j].geometry = .box(halfExtents: SIMD3(0.002, 0.01, 0.02))
        do {
            _ = try w.scene.applyingStartPoses(from: EditorScene(entities: altered))
            throw RuntimeError.invalid("Accepted changed bowl dimensions")
        } catch is ViewerError {}
    }
}

extension Workspace {
    // Run inside the isolated test window. Never send events to the global responder.
    func checkTyping(_ window: NSWindow) {
        Task { @MainActor in
            do {
                try await Task.sleep(for: .seconds(1))
                guard let content = window.contentView else { throw ViewerError.load("No test window") }
                @MainActor func fields(_ view: NSView) -> [NSTextField] {
                    if let text = view as? NSTextField, text.isEditable { return [text] }
                    return view.subviews.flatMap { fields($0) }
                }
                let inputs = fields(content)
                print("Editable fields", inputs.map(\.stringValue))
                guard let input = inputs.first(where: { $0.stringValue == "215" }),
                    let id = world.goalSelection, window.makeFirstResponder(input),
                    let entry = input.currentEditor() as? NSTextView
                else { throw ViewerError.load("No X field") }
                entry.selectAll(nil)
                entry.insertText("180", replacementRange: entry.selectedRange())
                try await Task.sleep(for: .seconds(0.25))
                entry.insertNewline(nil)
                try await Task.sleep(for: .seconds(0.5))
                guard let item = try world.goalScene().entity(id), abs(item.position.x - 0.18) < 1e-6,
                    abs(item.position.y + 0.046) < 1e-6, abs(item.position.z - 0.3) < 1e-6, !pendingFields,
                    world.scene.entity(id)?.position.x == 0.215
                else { throw ViewerError.load("Keyboard goal check failed") }
                capture(window, name: "typed", delay: 0.12)
                try await Task.sleep(for: .seconds(1.3))
                window.makeFirstResponder(nil)
                guard
                    let escape = NSEvent.keyEvent(
                        with: .keyDown, location: .zero, modifierFlags: [],
                        timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: window.windowNumber,
                        context: nil,
                        characters: "\u{1B}", charactersIgnoringModifiers: "\u{1B}", isARepeat: false, keyCode: 53)
                else {
                    throw ViewerError.load("Missing escape event")
                }
                if !window.performKeyEquivalent(with: escape) { window.sendEvent(escape) }
                try await Task.sleep(for: .seconds(0.25))
                guard world.goalSelection == nil else { throw ViewerError.load("Escape did not clear selection") }
                try Data("180".utf8).write(to: base.appendingPathComponent("typed-ok"))
                print("Text field, Return, Escape and Start separation passed")
            } catch { print("Field test failed", error) }
            window.close()
        }
    }
}
