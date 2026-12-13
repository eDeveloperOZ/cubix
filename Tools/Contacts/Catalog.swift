import Assets
import Foundation
import Scene
import SteelViewer
import simd

// Same MJCF options as SceneEditor.importRobot. Keep UI and project storage out of this tool.
struct Catalog {
    let arm, bowl: SceneDescription

    init(_ folder: URL) throws {
        var options = MJCFImporter.Options()
        options.groundIfMissing = false
        options.base = .fixed
        arm = try MJCFImporter(options: options).load(folder.appendingPathComponent("base.xml")).scene
        options.base = .asAuthored
        bowl = try MJCFImporter(options: options).load(folder.appendingPathComponent("bowl.xml")).scene
    }

    func fixture() -> EditorScene {
        var scene = EditorScene()
        scene.addTable()
        scene.addRobot(arm, name: "SO-101")
        let cube = scene.addCube()
        scene.add(name: "Bowl", model: bowl, start: SIMD3(0.215, 0.075, 0),
                  halfFootprint: SIMD2(repeating: 0.056))
        var items = scene.entities
        // Use Cubix's default placement even when linking the upstream editor.
        for i in items.indices where items[i].id == cube {
            items[i].position = SIMD3(0.215, -0.046, EditorScene.tableHeight)
        }
        return EditorScene(entities: items)
    }

    // Explicit replacement of stock collision sets only. Never rewrite the source
    // or carry over a task, training artifact or scene history to the new folder.
    func replacingContacts(in scene: EditorScene) throws -> EditorScene {
        var items = scene.entities
        var robots = 0, bowls = 0
        for i in items.indices {
            let current = items[i].model
            let source: SceneDescription
            let labels: [String]
            if items[i].kind == .robot {
                source = arm
                labels = ["upper_arm_shell", "lower_arm_shell", "fixed_pad", "moving_pad"]
                robots += 1
            } else if items[i].kind == .object && items[i].boxSize == nil {
                source = bowl
                labels = ["bowl_bottom"] + (0..<16).map { "bowl_wall_\($0)" }
                bowls += 1
            } else { continue }
            let filters: Set<SceneDescription.ShapePair> = items[i].kind == .robot
                ? [.init(0, 1), .init(2, 3)] : []
            guard Set(current.excludedShapePairs) == filters,
                  current.bodies.map(\.name) == source.bodies.map(\.name),
                  current.joints.map(\.name) == source.joints.map(\.name),
                  current.joints.map(\.kind) == source.joints.map(\.kind),
                  current.shapes.map(\.name) == labels,
                  current.shapes.allSatisfy({ old in
                      guard let shape = source.shapes.first(where: { $0.name == old.name }) else { return false }
                      var expected = shape
                      if old.name.hasPrefix("bowl_wall_") {
                          expected.pose.position.z = 0.022
                          expected.geometry = .box(halfExtents: SIMD3(0.0017, 0.0107412678, 0.0199123078))
                      }
                      return old.geometry == expected.geometry
                          && simd_distance(old.pose.position, expected.pose.position) < 1e-8
                          && abs(simd_dot(old.pose.rotation.vector, expected.pose.rotation.vector)) > 1 - 1e-8
                          && old.material.friction == expected.material.friction
                          && old.body == shape.body && old.collisionGroup == 1 && !old.visible
                          && old.gap == 0.001 && old.surfaceMargin == 0
                  }),
                  source.shapes.allSatisfy({ $0.collisionGroup == 1 && !$0.visible })
            else { throw RuntimeError.invalid("expected legacy stock collision set for " + items[i].name) }
            items[i].model.shapes = source.shapes
            items[i].model.excludedShapePairs = source.excludedShapePairs
        }
        guard robots == 1, bowls == 1 else { throw RuntimeError.invalid("expected one SO-101 and one bowl") }
        return EditorScene(entities: items)
    }
}
