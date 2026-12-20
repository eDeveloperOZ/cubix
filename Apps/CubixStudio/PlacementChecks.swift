import AppKit
import Scene
import SteelViewer
import SteelViewerRender
import simd

extension Workspace {
    func tryRimClick() throws {
        guard let bowl = editor.scene.entities.first(where: { $0.receptacle }) else {
            throw ViewerError.load("No bowl")
        }
        let p = SIMD3<Float>(Float(bowl.position.x), Float(bowl.position.y) + 0.034, 0.36)
        try world.clickProp(PointerRay(origin: p, direction: SIMD3(0, 0, -1), eye: p, forward: SIMD3(0, 0, -1)))
    }

    func checkTemplatePlacements(_ command: String) throws {
        template()
        let scene = editor.scene
        guard let arm = scene.entities.first(where: { $0.kind == .robot }),
            let cube = scene.entities.first(where: { $0.boxSize != nil }),
            let bowl = scene.entities.first(where: { $0.receptacle }),
            cube.position == SIMD3(0.215, -0.046, 0.3)
        else { throw ViewerError.load(world.issue ?? "Expected clean template") }
        if command == "templatePlacements" { try checkBoundaries(arm, cube, bowl) }
        func ray(_ x: Float, _ y: Float) -> PointerRay {
            let origin = SIMD3<Float>(x, y, 0.36)
            return PointerRay(origin: origin, direction: SIMD3(0, 0, -1), eye: origin, forward: SIMD3(0, 0, -1))
        }
        func reject(_ label: String, _ edit: () throws -> Void) throws {
            let previous = editor.scene.entities.map(\.placement)
            do { try edit() } catch {
                let message = String(describing: error)
                print(label, message)
                guard message.contains("intersects"), message.contains("Position unchanged"),
                    !message.contains("cannot load"), !message.contains("wall "),
                    editor.scene.entities.map(\.placement) == previous
                else {
                    throw ViewerError.load(label + " did not preserve the scene")
                }
                return
            }
            throw ViewerError.load("Expected rejection: " + label)
        }
        editor.select(arm.id)
        try world.clickProp(ray(0.215, -0.046))
        guard editor.selectedID == cube.id, editor.scene.entity(arm.id)?.position == arm.position,
            editor.scene.entity(cube.id)?.position == cube.position,
            StartGeometry.issue(editor.scene) == nil
        else {
            throw ViewerError.load("Direct cube click moved the arm or created an overlap")
        }
        print("Direct cube click with SO-101 selected selects Cube, both positions unchanged, clear")
        editor.select(arm.id)
        try reject("Base at cube") {
            try editor.configureSelection(position: cube.position, rotation: .zero, fixed: true, size: nil)
        }
        try reject("Base rotated at cube") {
            try editor.configureSelection(
                position: cube.position, rotation: SIMD3(0, 0, 67), fixed: true, size: nil)
        }
        try reject("Base placed by table click") { try world.clickProp(ray(0.155, -0.046)) }
        editor.select(cube.id)
        try reject("Cube placed by table click") { try world.clickProp(ray(0.1, 0)) }
        var candidate = PropPose(cube)
        candidate.millimeters = SIMD3(0, 0, 300)
        candidate.angles = SIMD3(0, 0, 33)
        try reject("Rotated cube into base") { try world.editProp(cube.id, pose: candidate) }
        let x = Float(bowl.position.x)
        let y = Float(bowl.position.y)
        editor.select(cube.id)
        try world.clickProp(ray(x, y))
        guard let placed = editor.scene.entity(cube.id), abs(placed.position.z - 0.3052) < 1e-5 else {
            throw ViewerError.load("Cavity was blocked")
        }
        print("Inside by click", placed.position * 1000)
        if command == "cavity" { return }
        try world.editProp(cube.id, pose: PropPose(cube))
        candidate = PropPose(cube)
        candidate.millimeters = SIMD3(215, 75, 305.2)
        try world.editProp(cube.id, pose: candidate)
        try world.editProp(cube.id, pose: PropPose(cube))
        candidate.millimeters.y += 28
        try reject("Numeric bowl wall") { try world.editProp(cube.id, pose: candidate) }
        editor.select(cube.id)
        try reject("Rim by click") { try world.clickProp(ray(x, y + 0.034)) }
        print("All rejected edits retained the previous position")
    }

    private func checkBoundaries(_ arm: SceneEntity, _ cube: SceneEntity, _ bowl: SceneEntity) throws {
        func check(_ ok: Bool, _ name: String) throws {
            if !ok { throw ViewerError.load("Geometry check failed · " + name) }
        }
        var inverted = bowl
        inverted.rotationDegrees.x = 180
        inverted.position = cube.position + SIMD3(0, 0, 0.015)
        var moved = arm
        moved.position = bowl.position
        for (first, second) in [(cube, inverted), (moved, bowl)] {
            do {
                try StartGeometry.validateEdit(EditorScene(entities: [second, first]), moved: first.id)
                throw ViewerError.load("Expected overlap in feedback check")
            } catch let conflict as StartGeometry.Conflict {
                try check(
                    conflict.description.contains("\(first.name) intersects \(second.name)")
                        && !conflict.description.contains("inside"), "unexpected container hint")
            }
        }
        var rejected = 0
        var total = 0
        for angle in [0.0, 45, 90, 180] {
            var robot = arm
            robot.rotationDegrees.z = angle
            for dy in stride(from: -60, through: 60, by: 10) {
                for dx in stride(from: -100, through: 100, by: 10) {
                    robot.position = cube.position + SIMD3(Double(dx), Double(dy), 0) / 1000
                    let issue = StartGeometry.issue(EditorScene(entities: [robot, cube]))
                    total += 1
                    if let issue {
                        try check(issue.contains("intersects"), "offset rejected for wrong reason")
                        rejected += 1
                    }
                    if abs(dx) <= 10 && abs(dy) <= 10 {
                        try check(issue != nil, "missed near base \(dx),\(dy) at \(angle)")
                    }
                }
            }
        }
        print("Template offset sweep", total, "rejected", rejected, "clear", total - rejected)
        // Leave a tiny physical proxy on *every* link, outside the tested cube.
        // The visible shell must still reject the overlap, even after rotation.
        var partial = arm
        partial.position = cube.position
        partial.rotationDegrees.z = 27
        partial.model.shapes = partial.model.bodies.indices.map { i in
            SceneDescription.Shape(
                name: "proxy", body: i, pose: .translation(0, 0, 0.8), geometry: .sphere(radius: 0.0001))
        }
        try check(
            StartGeometry.issue(EditorScene(entities: [cube, partial]))?.contains("intersects") == true,
            "partial coverage")
        // A closed 80 mm box with duplicate facets exercises containment and
        // coincident intersections on triangulation seams. The query box has a
        // 15 mm half width. Test a shared face, a gap, and 0.1 mm of overlap.
        let points: [SIMD3<Float>] = (0..<8).map { i in
            SIMD3(i & 1 == 0 ? -0.04 : 0.04, i & 2 == 0 ? -0.04 : 0.04, i & 4 == 0 ? -0.04 : 0.04)
        }
        var faces = [SIMD3<UInt32>]()
        for axis: UInt32 in [1, 2, 4] {
            let all: [UInt32] = [1, 2, 4]
            let other = all.filter { $0 != axis }
            for p: UInt32 in [0, axis] {
                let q = p | other[0]
                let r = p | other[1]
                let s = q | r
                faces.append(SIMD3(p, q, s))
                faces.append(SIMD3(p, r, s))
            }
        }
        let mesh = GuardMesh(
            TriangleMesh(positions: points, triangles: faces + faces, flatShaded: true), frame: .identity,
            link: "link")
        func hits(_ shape: SceneDescription.Geometry, _ x: Double) -> Bool {
            let part = SceneDescription.Shape(name: "prop", body: 0, geometry: shape)
            return mesh.intersects(Solid(part, root: .translation(x, 0, 0))!)
        }
        for geometry in [
            SceneDescription.Geometry.box(halfExtents: SIMD3(repeating: 0.015)),
            .sphere(radius: 0.015), .capsule(radius: 0.015, halfLength: 0.015),
            .cylinder(radius: 0.015, halfLength: 0.015),
        ] {
            try check(hits(geometry, 0), "containment")
            try check(!hits(geometry, 0.055) && !hits(geometry, 0.055001), "tangent or gap")
            try check(hits(geometry, 0.0549), "penetration")
        }
        try check(hits(.box(halfExtents: SIMD3(repeating: 0.085)), 0), "mesh enclosed by box")
        print("Partial coverage, seams, bidirectional containment, tangency, gap and penetration passed")
    }

}
