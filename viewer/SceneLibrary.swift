import Foundation
import Scene
import SteelViewer

struct SceneLibrary {
    let projects, directory, arm: URL
    let objects: [EditorCatalog.Object]

    init(projects: URL, assets: URL) throws {
        self.projects = projects
        arm = assets.appendingPathComponent("base.xml")
        let fm = FileManager.default
        if let path = ProcessInfo.processInfo.environment["CUBIX_SCENES"] {
            guard path.hasPrefix("/") else { throw ViewerError.load("CUBIX_SCENES must be an absolute directory") }
            directory = URL(fileURLWithPath: path, isDirectory: true)
        } else {
            directory = try fm.url(for: .applicationSupportDirectory, in: .userDomainMask,
                                   appropriateFor: nil, create: true).appendingPathComponent("Cubix/Scenes")
        }
        try fm.createDirectory(at: directory, withIntermediateDirectories: true)
        let bowl = try SceneEditor.importRobot(at: assets.appendingPathComponent("bowl.xml"), fixedBase: false).scene
        objects = [
            .init(name: "Bowl") {
                $0.addProp("Bowl", model: bowl, half: SIMD2(repeating: 0.056))
            },
            .init(name: "Tray") {
                $0.addProp("Tray", model: Self.tray, half: SIMD2(repeating: 0.052))
            }
        ]
    }

    private static var tray: SceneDescription {
        var tray = SceneDescription(name: "Tray")
        tray.bodies.append(.box(name: "Tray", mass: 0.12, halfExtents: SIMD3(0.052,0.052,0.012)))
        tray.joints.append(.free("tray_free", child: 0, pose: .translation(0,0,0.0002)))
        func panel(_ center: SIMD3<Double>, _ half: SIMD3<Double>) {
            var shape = SceneDescription.Shape(name: "Tray panel", body: 0, pose: .init(position: center),
                                               geometry: .box(halfExtents: half))
            shape.color = SIMD3(0.14,0.32,0.76)
            tray.shapes.append(shape)
        }
        panel(SIMD3(0,0,0.0025), SIMD3(0.052,0.052,0.0025))
        for side in [-0.05, 0.05] {
            panel(SIMD3(side,0,0.016), SIMD3(0.002,0.052,0.011))
            panel(SIMD3(0,side,0.016), SIMD3(0.048,0.002,0.011))
        }
        return tray
    }
}

extension SceneEntity {
    var receptacle: Bool {
        kind == .object && model.joints.count == 1 &&
            ["bowl_free", "tray_free"].contains(model.joints.first?.name ?? "")
    }
}

// Try nearby positions on the same table before falling back to Steel's free-space search.
extension EditorScene {
    mutating func addProp(_ name: String, model: SceneDescription, half: SIMD2<Double>,
                          original: SceneEntity? = nil) -> UUID {
        let table = entities.first { $0.kind == .table }
        let base = table?.position ?? .zero
        let center = original.map { $0.position - base } ?? SIMD3(0.215, 0.075, 0)
        let gap = 2 * half.max() + 0.02
        let offsets = [SIMD3<Double>.zero, SIMD3(gap,0,0), SIMD3(-gap,0,0),
                       SIMD3(0,gap,0), SIMD3(0,-gap,0), SIMD3(-2*gap,0,0)]
        for offset in offsets {
            let point = center + offset
            if table != nil && (abs(point.x) + half.x > EditorScene.halfWidth ||
                                abs(point.y) + half.y > EditorScene.halfDepth) { continue }
            if entities.contains(where: { other in
                guard other.kind != .table else { return false }
                let diff = other.position - base - point
                let margin = other.halfFootprint + half + SIMD2(repeating: 0.009)
                return abs(diff.x) < margin.x && abs(diff.y) < margin.y
            }) { continue }
            #if NATIVE
            // The base footprint misses overhanging arm links. Try the next
            // offset before committing a duplicate that the editor would reject.
            if let original {
                var candidate = self
                let id = candidate.add(name: name, model: model, start: point, spacing: gap, halfFootprint: half)
                guard var copy = candidate.entity(id) else { continue }
                copy.fixedBase = original.fixedBase
                copy.rotationDegrees = original.rotationDegrees
                copy.boxSize = original.boxSize
                guard (try? StartGeometry.validate(candidate, replacing: copy)) != nil else { continue }
                self = candidate
                return id
            }
            #endif
            return add(name: name, model: model, start: point, spacing: gap, halfFootprint: half)
        }
        return add(name: name, model: model, start: center, spacing: gap, halfFootprint: half)
    }
}
