import Foundation
import SteelViewer
import SteelViewerRender
import simd

extension Workspace {
    // Render the mounted sensor independently of the policy input and the visible orbit.
    private func checkFrame(_ wrist: String) throws {
        let w = world
        guard let session = w.session, let lens = w.viewpoints.first(where: { $0.id == wrist }),
            w.cameraID == "scene", w.feed == wrist, let experiment = w.experiment
        else {
            throw ViewerError.load("Observer changed the RGB input")
        }
        let stage = try ViewerStage.session(session, of: session.content, playing: false, drawsCollision: false)
        let frame = HeadlessCapture(stage: stage, width: 640, height: 360)
        let poses = session.bodyPoses()
        try stage.player.renderScene.update(poses: poses)
        try lens.apply(stage, poses: poses)
        let rgb = try frame.render()
        var grid = RGBGrid()
        let expected = try grid.observe(bgra: rgb.pixels, stride: rgb.bytesPerRow)
        try w.tick()
        let actual = experiment.image
        guard actual.count == 1728, expected.count == actual.count, Set(expected).count > 8,
            zip(actual, expected).allSatisfy({ abs($0 - $1) < 0.0001 })
        else {
            throw ViewerError.load("Recorded or live RGB differs from wrist pixels")
        }
        print("Wrist grid matched", w.step, actual.count)
    }

    func verifyPair(rgb: Bool) throws {
        let w = world
        let root = base.appendingPathComponent(rgb ? "Wrist" : "Placement")
        template()
        guard let bowl = editor.scene.entities.first(where: { $0.receptacle }),
            let arm = editor.scene.entities.first(where: { $0.kind == .robot })
        else {
            throw ViewerError.load("Missing fixture")
        }
        let wrist = "wrist_" + arm.id.uuidString
        if rgb {
            editor.select(bowl.id)
            try editor.deleteSelection()
        }
        try persist(to: root)
        try switchMode("Task")
        try w.choose(rgb ? .joints : .placement)
        w.task.observation = rgb ? wrist : nil
        w.worlds = 2
        w.rounds = 2
        if rgb {
            try switchMode("Demonstrate")
            try w.run("Demonstrate", timed: false)
            try checkFrame(wrist)
            while w.running { try w.tick() }
            guard w.successes == 1, w.episodes == 1 else { throw ViewerError.load("Bad recording") }
        }
        try switchMode("Train")
        if rgb {
            guard let experiment = w.experiment else { throw ViewerError.load("Missing RGB experiment") }
            print(try experiment.fit(camera: w.task.observation!) { _ in }.message ?? "")
        } else {
            try w.run("Train", timed: false)
            while w.running { try w.tick() }
            print(w.status)
        }
        guard let cube = w.cubes.first else { throw ViewerError.load("No cube") }
        try switchMode("Build")
        var pose = PropPose(cube)
        pose.millimeters.x -= rgb ? 35 : 6
        try w.editProp(cube.id, pose: pose)
        try switchMode("Evaluate")
        guard let model = records.first(where: { $0.method == (rgb ? "RGB" : "Placement") }) else {
            throw ViewerError.load("No saved weights")
        }
        let source = try snapshotFiles(model.scene)
        // Reopen the workspace before each pair of comparisons, in both orders.
        for reopen in [false, true] {
            if reopen {
                try load(root)
                try switchMode("Evaluate")
            }
            for current in [reopen, !reopen] {
                try inspect(model, currentLayout: current)
                guard let exp = w.experiment, exp.run.path != model.run.path,
                    exp.run.lastPathComponent == model.run.lastPathComponent, w.selected == model.method,
                    try Data(contentsOf: exp.run.appendingPathComponent(model.method + ".safetensors"))
                        == Data(contentsOf: model.weight)
                else { throw ViewerError.load("Wrong checkpoint") }
                try w.selectCamera("scene")
                try w.run("Evaluate", timed: false)
                let slot = w.scene.entities.prefix { $0.id != cube.id }.reduce(0) { $0 + $1.model.bodies.count }
                guard let session = w.session else { throw ViewerError.load("Missing simulation") }
                let start = session.bodyPoses()[session.content.solverBodyOfDescriptionBody[slot]].position
                let x = current ? pose.millimeters.x / 1000 : cube.position.x
                guard simd_distance(start, SIMD3(Float(x), -0.046, 0.315)) < 0.00001 else {
                    throw ViewerError.load("Wrong simulated start \(start)")
                }
                if rgb {
                    try checkFrame(wrist)
                    try w.selectCamera(wrist)
                    for _ in 0..<5 { try w.tick() }
                    try w.selectCamera("scene")
                    try checkFrame(wrist)
                }
                while w.running { try w.tick() }
                guard let result = comparison[current ? .current : .original], result.reward.isFinite,
                    result.success == (w.successes == 1), w.policies == [model.method]
                else { throw ViewerError.load("Missing fixed result") }
                print("Reopened", reopen, "cube", start * 1000, w.status)
            }
            guard comparison.count == 2 else { throw ViewerError.load("Lost score") }
            returnToCurrent()
            guard w.issue == nil, comparison.isEmpty, try snapshotFiles(model.scene) == source else {
                throw ViewerError.load("Review changed the source")
            }
        }
    }
}
