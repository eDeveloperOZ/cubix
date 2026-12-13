import Foundation
import Scene
import Solver
import Collision
import SteelViewer
import simd

struct Placement: Codable {
    var arm, object, destination: UUID
    var cubeX = 8, cubeY = 8, goalX = 8, goalY = 8
    var seed = 42
}

// Only the task adapter knows about the calibrated arm and jaw contacts.
// Resolve body and joint offsets from instance IDs even if several bowls share a name.
struct PlacementProbe {
    let compiled: CompiledScene
    let cube, container, left, right: Int
    let starts: [Int]
    let binding: RigidContactBinding
    let producer: RigidContactCPUProducer

    init(_ scene: EditorScene, _ goal: Placement, _ compiled: CompiledScene) throws {
        self.compiled = compiled
        func resolve(_ id: UUID) throws -> (Int, Int) {
            let prefix = scene.entities.prefix { $0.id != id }
            let body = prefix.reduce(0) { $0 + $1.model.bodies.count }
            let joint = prefix.reduce(0) { $0 + $1.model.joints.count }
            guard let item = scene.entity(id), item.model.bodies.count == 1,
                  item.model.joints.first?.kind == .free, item.fixedBase != true,
                  let index = compiled.sceneJointOfSteelJoint.firstIndex(of: joint) else {
                throw ViewerError.load("Choose two movable objects")
            }
            return (compiled.steelBodyOfSceneBody[body], Int(compiled.model.jointQStart[index]))
        }
        let source = try resolve(goal.object), target = try resolve(goal.destination)
        cube = source.0
        container = target.0
        starts = [source.1, target.1]
        guard scene.entity(goal.arm)?.fixedBase == true, scene.entity(goal.destination)?.receptacle == true,
              let left = compiled.body(named: "gripper"), let right = compiled.body(named: "moving_jaw_so101_v1"),
              let binding = compiled.contacts else { throw ViewerError.load("Use the fixed Cubix SO-101, a cube and a bowl or tray") }
        self.left = left
        self.right = right
        self.binding = binding
        producer = try binding.makeCPUProducer()
    }

    func reset(_ content: inout SimulationContent, shifts: [[Double]]) throws {
        content.frameDt = 1 / 30
        content.substeps = 16
        content.controlSubsteps = 16
        content.options.iterations = 48
        content.capacity = SteelCapacity(maxRowsPerWorld: 256, maxContactPairsPerWorld: 96)
        let stride = content.initialState.q.count / compiled.worldCount
        guard shifts.count == compiled.worldCount, shifts.allSatisfy({ $0.count == 4 }) else {
            throw ViewerError.load("Invalid placement batch")
        }
        for (w, shift) in shifts.enumerated() {
            for k in 0..<4 {
                content.initialState.q[w * stride + starts[k/2] + k%2] += Float(shift[k] / 1000)
            }
        }
    }

    func sample(_ poses: [Transform]) throws -> [[Float]] {
        let n = compiled.worldCount
        let stride = poses.count / n
        let input = zip(binding.bodyTargets, poses).map { BodyPoseRecord(body: $0, position: $1.position, rotation: $1.rotation) }
        let stream = try producer.detect(poses: BodyPoseStream(records: input), capacity: 512 * n)
        guard stream.count == stream.candidateCount else { throw ViewerError.load("Contact stream overflow") }
        var neighbors = [Set<Int>](repeating: [], count: n)
        func owner(_ s: Int32) -> Int {
            s < 0 ? -1 : Int(compiled.model.contactBodyOfShape[Int(s)])
        }
        for c in stream.records.prefix(stream.count) {
            let a = owner(c.shapeA), b = owner(c.shapeB)
            if a == cube { neighbors[Int(c.worldIndex)].insert(b) }
            if b == cube { neighbors[Int(c.worldIndex)].insert(a) }
        }
        return (0..<n).map { w in
            let i = w * stride + cube, j = w * stride + container
            let p = compiled.descriptionFramePose(poses[i], steelBody: i).position
            let t = compiled.descriptionFramePose(poses[j], steelBody: j)
            let b = t.position
            let up = t.rotation.act(SIMD3<Float>(0,0,1)).z
            return [p.x,p.y,p.z,b.x,b.y,b.z,neighbors[w] == [left,right] ? 1 : 0,
                    neighbors[w] == [container] ? 1 : 0,up]
        }
    }
}

extension World {
    var cubes: [SceneEntity] {
        scene.entities.filter { $0.boxSize == SIMD3<Double>(repeating: 0.03) && $0.fixedBase == false }
    }
    var containers: [SceneEntity] { scene.entities.filter(\.receptacle) }
    var defaultPlacement: Placement? {
        let arms = scene.entities.filter { $0.kind == .robot }
        guard arms.count == 1, let arm = arms.first, arm.fixedBase == true,
              arm.model.bodies.contains(where: { $0.name == "wrist_camera" }),
              let cube = cubes.first, let bin = containers.first else { return nil }
        return Placement(arm: arm.id, object: cube.id, destination: bin.id)
    }

    func setPlacement(_ p: Placement?) throws {
        task.placement = p
        task.horizon = p == nil ? 60 : 248
        task.hold = p == nil ? 6 : 15
        task.instruction = p == nil ? "Reach and hold the target joint angles" : "Lift the selected cube and release it inside the selected container"
        try preview(1)
    }

    func goalScene() throws -> EditorScene {
        var items = scene.entities
        guard let g = task.placement, let i = items.firstIndex(where: { $0.id == g.object }),
              let bin = scene.entity(g.destination) else { throw ViewerError.load("Choose a cube and a container") }
        items[i].position = bin.position + SIMD3(0,0,0.0052)
        return EditorScene(entities: items)
    }
}

extension World {
    func checkPlacement() throws {
        let dir = projects.appendingPathComponent("check-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        print("Goal check",dir.path)
        try editor.addObject(EditorCatalog.table)
        try editor.addRobot(SceneEditor.importRobot(at: library.arm), name: "SO-101", catalogSource: CatalogRobotAssets.so101.upstreamModel)
        try editor.addObject(EditorCatalog.cube)
        let useTray = ProcessInfo.processInfo.environment["CUBIX_GOAL_CHECK"] == "tray"
        try editor.addObject(library.objects[useTray ? 1 : 0])
        func shot(_ stage: ViewerStage?, _ name: String) throws {
            guard let stage else { throw ViewerError.load("Missing preview") }
            try HeadlessCapture(stage: stage, width: 800, height: 600).writePNG(to: dir.appendingPathComponent(name + ".png"))
        }
        let original = editor.scene.entities
        editor.select(original.last?.id)
        try editor.duplicateObject()
        guard editor.scene.entities.count == original.count + 1,
              editor.scene.entities.last?.support == original.first?.id,
              editor.selectedID != original.last?.id else { throw ViewerError.load("Duplicate failed") }
        try editor.deleteSelection()
        try shot(editor.stage, "build")
        try begin()
        try shot(stage, "task")
        guard task.placement != nil, let url = project else { throw ViewerError.load("Missing placement") }
        try preview(1, goal: true)
        try shot(stage, "goal")
        guard scene.entities.map(\.position) == original.map(\.position) else { throw ViewerError.load("Goal changed start") }
        try change("Train")
        rounds = useTray ? 2 : 4
        try run(mode, timed: false)
        while running { try tick() }
        print(status)
        try change("Build")
        try editor.openScene(EditorScene.load(from: url), from: url)
        try shot(editor.stage, "reopened")
        try change("Evaluate")
        guard selected == "Placement" else { throw ViewerError.load("Missing placement checkpoint") }
        for vary in [false, true] {
            varyEvaluation = vary
            try run(mode, timed: false)
            while running { try tick() }
            print(status)
            try shot(stage, vary ? "varied" : "evaluated")
            guard successes == 1 else { throw ViewerError.load("Missed target") }
        }
        if useTray {
            try change("Demonstrate")
            try run(mode, timed: false)
            while running { try tick() }
            print(status)
            guard episodes == 1 else { throw ViewerError.load("Missing placement recording") }
        }
    }
}
