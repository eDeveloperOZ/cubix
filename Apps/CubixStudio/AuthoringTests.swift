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
