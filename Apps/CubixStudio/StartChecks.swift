import AppKit
import Scene
import SteelViewer
import SteelViewerRender
import SwiftUI
import simd

// Only used in the isolated window test. Deliver both events directly to this
// window, never through the system event queue or the current key window.
struct TemplateTarget: NSViewRepresentable {
    final class Marker: NSView {
        override func hitTest(_ point: NSPoint) -> NSView? { nil }
    }
    func makeNSView(context: Context) -> Marker { Marker() }
    func updateNSView(_ nsView: Marker, context: Context) {}
}

extension Workspace {
    func exerciseTemplate(_ window: NSWindow, empty: Bool) {
        Task { @MainActor in
            @MainActor func marker(_ parent: NSView) -> NSView? {
                if parent is TemplateTarget.Marker { return parent }
                return parent.subviews.lazy.compactMap { marker($0) }.first
            }
            do {
                try await Task.sleep(for: .seconds(1))
                @MainActor func click() throws {
                    guard let view = window.contentView, let target = marker(view) else {
                        throw ViewerError.load("Missing template button")
                    }
                    let center = target.convert(NSPoint(x: target.bounds.midX, y: target.bounds.midY), to: nil)
                    for kind in [NSEvent.EventType.leftMouseDown, .leftMouseUp] {
                        guard
                            let event = NSEvent.mouseEvent(
                                with: kind, location: center, modifierFlags: [],
                                timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: window.windowNumber,
                                context: nil, eventNumber: 1, clickCount: 1, pressure: 1)
                        else { return }
                        window.sendEvent(event)
                    }
                }
                if empty {
                    try click()
                    try await Task.sleep(for: .seconds(0.6))
                    guard editor.scene.isEmpty else { throw ViewerError.load("Expected empty floor") }
                }
                try click()
                try await Task.sleep(for: .seconds(1.4))
                guard editor.scene.entities.count == 4, editor.selectedID == nil,
                    editor.scene.entities.first(where: { $0.kind == .robot })?.position == SIMD3(0, 0, 0.3),
                    stageClickCount == 0, editor.startIssue == nil
                else { throw ViewerError.load("Template click leaked or placement armed") }
                capture(window, name: "templateClick", delay: 0.05)
                try await Task.sleep(for: .seconds(1))
                try Data("OK".utf8).write(to: base.appendingPathComponent("click-ok"))
                print("Template button clicked · 0 canvas events · no selection")
            } catch { print("Template check failed", error) }
        }
    }

    func verifyStart() throws {
        func check(_ test: Bool, _ name: String) throws {
            if !test { throw ViewerError.load("Start regression: " + name) }
        }
        func blocked(_ label: String, _ action: () throws -> Void) throws {
            do { try action() } catch {
                let text = StartGeometry.message(error)
                try check(text.contains("intersects") && text.contains("SO-101"), label + " · " + text)
                print("Blocked", label, text)
                return
            }
            throw ViewerError.load("Unexpectedly allowed " + label)
        }
        template()
        let valid = editor.scene
        guard let arm = valid.entities.first(where: { $0.kind == .robot }),
            let bowl = valid.entities.first(where: { $0.receptacle }),
            let cube = valid.entities.first(where: { $0.boxSize != nil })
        else {
            throw ViewerError.load(world.issue ?? "Missing template")
        }
        try check(arm.position == SIMD3(0, 0, 0.3) && editor.selectedID == nil, "selected robot")
        let reference: [(String, UUID, Double, Double, Double, Bool)] = [
            ("template", arm.id, 0, 0, 300, false),
            ("translated_arm", arm.id, -100, 0, 300, false),
            ("arm_click", arm.id, 160, 43, 300, true),
            ("arm_fields", arm.id, 160, 43, 300, true),
            ("bowl_base_shoulder", bowl.id, 55, 32, 300, true),
            ("cube_base_shoulder", cube.id, 42, 0, 300, true),
            ("bowl_shoulder", bowl.id, 130, 0, 300, true),
            ("bowl_forward_clear", bowl.id, 145, 0, 300, false),
            ("cube_shoulder", cube.id, 100, 0, 300, true),
            ("cube_forward_clear", cube.id, 105, 0, 300, false),
            ("bowl_side_clear", bowl.id, 0, -120, 300, false),
            ("bowl_rear_clear", bowl.id, -110, -20, 300, false),
            ("bowl_upper_arm", bowl.id, 113, -18, 395, true),
        ]
        for (name, id, x, y, z, reject) in reference {
            var item = valid.entity(id)!
            item.position = SIMD3(x, y, z) / 1000
            if reject {
                try blocked(name) { try StartGeometry.validate(valid, replacing: item) }
            } else {
                try StartGeometry.validate(valid, replacing: item)
                print("Clear", name)
            }
        }
        do {
            try StartGeometry.validate(valid, actual: [])
            throw RuntimeError.invalid("Missing bodies accepted")
        } catch is ViewerError { print("Partial pose mapping rejected") }
        // Surfaces at exact contact, or with a positive gap, must not block a start.
        let pad = SceneDescription.Shape(
            name: "Pad", body: 0, geometry: .box(halfExtents: SIMD3(0.004, 0.008, 0.014)))
        let jaw = Solid(pad, root: ScenePose())!
        for x in [0.019, 0.019001] {
            let box = Solid(cube.model.shapes[0], root: ScenePose(position: SIMD3(x, 0, 0)))!
            try check(!jaw.intersects(box), "tangent jaw")
        }
        print("13 reference cases and tangent contact passed")
        let wrong = SIMD3<Double>(0.16023901104927063, 0.04298609495162964, 0.3)
        let eye = SIMD3<Float>(Float(wrong.x), Float(wrong.y), 0.49)
        let ray = PointerRay(origin: eye, direction: SIMD3(0, 0, -1), eye: eye, forward: SIMD3(0, 0, -1))
        try world.clickProp(ray)
        try check(editor.scene.entity(arm.id)?.position == arm.position, "first table click")
        editor.select(arm.id)
        try blocked("robot click") { try world.clickProp(ray) }
        try blocked("robot fields") {
            try editor.configureSelection(position: wrong, rotation: .zero, fixed: true, size: nil)
        }
        try check(editor.scene.entity(arm.id)?.position == arm.position, "failed edit moved robot")
        var bowlPose = PropPose(bowl)
        bowlPose.millimeters = (bowl.position - wrong + arm.position) * 1000
        try blocked("bowl fields") { try world.editProp(bowl.id, pose: bowlPose) }
        editor.select(bowl.id)
        let eye2 = SIMD3<Float>(0.130, 0, 0.37)
        let other = PointerRay(origin: eye2, direction: SIMD3(0, 0, -1), eye: eye2, forward: SIMD3(0, 0, -1))
        try blocked("bowl click") { try world.clickProp(other) }
        try check(editor.scene.entity(bowl.id)?.position == bowl.position, "failed edit moved bowl")
        let poses = try StartGeometry.poses(arm)
        guard let shell = arm.model.shapes.first(where: { $0.name.contains("upper_arm") }),
            let body = shell.body
        else { throw ViewerError.load("No upper arm") }
        var part = cube
        part.position = (poses[body] * shell.pose).position - SIMD3(0, 0, 0.015)
        try blocked("arm link") { try AuthoringGeometry.validate(part, in: valid) }
        var moved = valid
        moved.remove(cube.id)
        try check(
            moved.configure(arm.id, position: SIMD3(0.115, -0.046, 0.3), rotation: .zero, fixed: true, size: nil),
            "offset fixture")
        try editor.openScene(moved)
        try blocked("add cube") { try editor.addObject(EditorCatalog.cube) }
        try check(editor.scene.entities.count == 3, "invalid addition persisted")
        try editor.openScene(valid)
        // A rotated shoulder changes the mesh that guards the cube, independently of the root.
        var turned = arm
        guard let pan = turned.model.joints.firstIndex(where: { $0.name == "shoulder_pan" }) else {
            throw ViewerError.load("Missing shoulder joint")
        }
        turned.model.joints[pan].position = [Double.pi / 2]
        var probe = cube
        probe.position = SIMD3(0.0388353, -0.0611647, 0.372)
        try StartGeometry.validate(EditorScene(entities: [arm, probe]))
        try blocked("articulated shoulder") { try StartGeometry.validate(EditorScene(entities: [turned, probe])) }
        var invalid = valid
        try check(
            invalid.configure(arm.id, position: wrong, rotation: .zero, fixed: true, size: nil), "invalid fixture")
        try blocked("layout") { _ = try valid.applyingStartPoses(from: invalid) }
        let original = base.appendingPathComponent("Bad")
        try invalid.save(to: original)
        let files = try snapshotFiles(original)
        try load(original)
        try check(editor.startIssue != nil, "silent load")
        try check(
            StartGeometry.previewWarning(editor.scene, slots: editor.bodySlots, displayed: editor.diagnosticPoses)
                != nil, "visual overlap")
        try check(
            StartGeometry.previewWarning(editor.scene, slots: [], displayed: editor.diagnosticPoses) == nil,
            "partial slots")
        try blocked("preview") { try editor.togglePreview() }
        try blocked("begin") { try world.begin() }
        for mode in ["Task", "Demonstrate", "Train", "Evaluate"] {
            try blocked(mode) { try switchMode(mode) }
            try blocked("direct " + mode) { try world.run(mode, timed: false) }
        }
        try check(
            world.experiment == nil && world.session == nil && world.project == nil, "created invalid experiment")
        try check(try snapshotFiles(original) == files, "legacy modified")
        editor.select(arm.id)
        try editor.configureSelection(position: arm.position, rotation: .zero, fixed: true, size: nil)
        try check(editor.startIssue == nil, "repair")
        try check(StartGeometry.previewWarning(editor.scene, slots: editor.bodySlots,
            displayed: editor.diagnosticPoses) == nil, "repair left a stale visual warning")
        editor.select(cube.id)
        try editor.duplicateObject()
        try check(editor.scene.entities.count == 5 && editor.startIssue == nil, "duplicate")
        try editor.deleteSelection()
        try switchMode("Task")
        try world.choose(.placement)
        // World 4 alone has an invalid reset. No sampling, advance or policy call is allowed.
        var shifts = Array(repeating: [0.0, 0, 0, 0], count: 4)
        shifts[3] = [0, 0, -wrong.x * 1000, -wrong.y * 1000]
        try blocked("only world 4") { try world.preview(4, shifts: shifts) }
        try world.choose(.joints)
        world.worlds = 4
        world.rounds = 1
        world.method = "Imitation"
        try switchMode("Train")
        try world.run("Train", timed: false)
        while world.running { try world.tick() }
        try check(world.n == 4 && world.step == 60 && world.policies.contains("Imitation"), "4 × 60")
        print("Repaired Joint reach", world.n, world.step, world.status)
    }
}
