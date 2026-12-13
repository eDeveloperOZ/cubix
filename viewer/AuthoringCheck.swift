import AppKit
import SwiftUI
import SteelViewer
import SteelViewerRender

extension World {
    func checkAuthoring(_ studio: Studio, window: Bool) throws {
        try editor.addObject(EditorCatalog.table)
        try editor.addRobot(SceneEditor.importRobot(at: library.arm), name: "SO-101", catalogSource: CatalogRobotAssets.so101.upstreamModel)
        try editor.addObject(EditorCatalog.cube)
        try editor.addObject(library.objects[0])
        try begin()
        guard task.objects?.isEmpty == true, let cube = cubes.first, let bowl = containers.first,
              let project, let wrist = viewpoints.first(where: { $0.wrist != nil }) else {
            throw ViewerError.load("Expected a blank goal and a wrist view")
        }
        if window {
            var error: Error?
            var changes = 0
            let sequence: [GoalKind] = [.placement,.joints,.objects,.joints,.placement,.objects]
            ViewerWindow.run(title: "Cubix · goal transition check") { window in
                for (index, kind) in sequence.enumerated() {
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.7 * Double(index+1)) {
                        do { try self.choose(kind); changes += 1 }
                        catch let failure { error = failure }
                    }
                }
                DispatchQueue.main.asyncAfter(deadline: .now() + 5.6) { window.close() }
                return WorldView(w: self,s: studio)
            }
            if let error { throw error }
            guard changes == sequence.count else { throw ViewerError.load("Incomplete UI check") }
            print("SwiftUI goal transitions", changes)
            return
        }
        func shot(_ name: String) throws {
            guard let stage else { throw ViewerError.load("Missing viewer") }
            try HeadlessCapture(stage: stage,width:640,height:360).writePNG(to: projects.appendingPathComponent(name + ".png"))
        }
        try preview(1,goal:true)
        guard try goalScene().entity(cube.id)?.position == cube.position else { throw ViewerError.load("Unexpected automatic placement") }
        var flip = ObjectGoal(bowl)
        flip.rotation.x = 180
        flip.position.z += bowl.bottomOffset - flip.apply(to: bowl).bottomOffset
        try setObject(flip)
        var stack = ObjectGoal(cube)
        stack.position = flip.position
        stack.matchRotation = false
        pickingTarget = stack
        guard let offset = stage?.player.renderScene.worldOffsets.first else { throw ViewerError.load("Missing world") }
        let eye = SIMD3<Float>(flip.position) + offset + SIMD3(0,0,0.3)
        try placeTarget(at: PointerRay(origin: eye, direction: SIMD3(0,0,-1), eye: eye, forward: SIMD3(0,0,-1)))
        guard let placed = task.objects?.last, placed.id == cube.id,
              abs(placed.position.z - flip.position.z) < 0.004, flip.position.z > bowl.position.z + 0.033 else {
            throw ViewerError.load("Surface placement mismatch")
        }
        try shot("goal")
        try preview(1)
        try shot("start")
        try addCamera()
        let fixed = cameraID
        try selectCamera(wrist.id)
        try shot("wrist")
        try selectCamera("scene")
        task.horizon = 30
        worlds = 2
        rounds = 2
        try change("Train")
        try run(mode, timed:false)
        while running { try tick() }
        print(status)
        try change("Build")
        try editor.openScene(EditorScene.load(from: project),from:project)
        try change("Evaluate")
        guard task.objects?.map(\.id) == [bowl.id,cube.id], selected == "Trajectory",
              viewpoints.contains(where: { $0.id == fixed }) else { throw ViewerError.load("Incomplete project reload") }
        try run(mode,timed:false)
        while running { try tick() }
        print(status)
        guard successes == 0 else { throw ViewerError.load("Unmoved objects incorrectly passed") }
        try change("Task")
        try choose(.joints)
        try selectCamera(wrist.id)
        try change("Demonstrate")
        recordRGB = true
        try run(mode,timed:false)
        while running { try tick() }
        print(status)
        try change("Train")
        _ = try request("rgbTrain",["camera":wrist.id])
        print(status)
        try change("Evaluate")
        selected = "RGB"
        try run(mode,timed:false)
        while running {
            if step == 10 { try selectCamera(fixed) }
            try tick()
        }
        print(status)
        guard successes == 1, feed == wrist.id, cameraID == fixed, step == task.horizon else { throw ViewerError.load("Camera changed during inference") }
    }
}
