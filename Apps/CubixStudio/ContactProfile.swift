import Foundation
import Scene
import SteelViewer
import simd

extension SceneDescription {
    // Saved quaternions may have been normalized or negated on reload.
    func sameContacts(as other: Self) -> Bool {
        guard shapes.count == other.shapes.count,
            Set(excludedShapePairs) == Set(other.excludedShapePairs)
        else { return false }
        return zip(shapes, other.shapes).allSatisfy { a, b in
            a.name == b.name && a.body == b.body && a.geometry == b.geometry
                && a.material == b.material && a.gap == b.gap && a.surfaceMargin == b.surfaceMargin
                && a.adhesion == b.adhesion && a.minTorsionalPatchRadius == b.minTorsionalPatchRadius
                && a.collisionGroup == b.collisionGroup && a.world == b.world
                && a.hullRepresentsPrimitive == b.hullRepresentsPrimitive
                && simd_distance(a.pose.position, b.pose.position) < 1e-9
                && abs(simd_dot(a.pose.rotation.vector, b.pose.rotation.vector)) > 1 - 1e-12
        }
    }
}

extension EditorScene {
    // Report the saved geometry itself, independent of the version of the running app.
    var contactSummary: String {
        var labels = [String]()
        for item in entities {
            let shapes = item.model.shapes
            if item.kind == .robot && shapes.contains(where: { $0.name == "fixed_pad" }) {
                labels.append("Arm · \(shapes.count) shapes")
            }
            if let wall = shapes.first(where: { $0.name == "bowl_wall_0" }), case .box(let half) = wall.geometry {
                labels.append(String(format: "Bowl wall · %.1f mm", half.x * 2000))
            }
        }
        return labels.joined(separator: "   ")
    }
}
