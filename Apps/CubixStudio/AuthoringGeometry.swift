import Foundation
import Scene
import SteelViewer
import simd

// The inspector uses world X/Y and the height of the lowest collision point.
// Steel stores a placement origin which can be above that point after rotation.
struct PropPose: Equatable {
    var millimeters: SIMD3<Double>
    var angles: SIMD3<Double>
    var size: SIMD3<Double>?
    var fixed: Bool?

    init(_ item: SceneEntity) {
        millimeters = 1000 * (item.position + SIMD3(0, 0, item.bottomOffset))
        angles = item.rotationDegrees
        size = item.boxSize.map { $0 * 1000 }
        fixed = item.fixedBase
    }

    func applying(to item: SceneEntity) throws -> SceneEntity {
        guard simd_length(millimeters) < 1e6, simd_length(angles) < 1e4 else {
            throw ViewerError.load("Enter finite world coordinates in millimetres and angles in degrees.")
        }
        var next = item
        if let size {
            guard size.min() > 0, size.max() < 1e6, simd_length(size).isFinite else {
                throw ViewerError.load("Box dimensions must be positive.")
            }
            next.boxSize = size / 1000
            next.model = .editorBox(half: size / 2000)
        }
        next.fixedBase = fixed
        next.rotationDegrees = angles
        next.position = millimeters / 1000 - SIMD3(0, 0, next.bottomOffset)
        return next
    }
}

// Separating-axis checks on individual collision primitives leave vessel interiors open.
// Boxes are exact. Cylinder bases use a 64-sided outer prism (< 0.042 mm radial excess
// on the template bowl). A contact within 0.01 mm is allowed for float ray round-off.
private struct Solid {
    typealias V = SIMD3<Double>
    let name: String
    let center: V
    let axes: [V]
    let edges: [V]
    let half: V
    let radius: Double?
    static let tolerance = 0.00001

    init?(_ shape: SceneDescription.Shape, root: ScenePose) {
        let pose = root * shape.pose
        name = shape.name.replacingOccurrences(of: "_", with: " ")
        center = pose.position
        let xyz = [V(1, 0, 0), V(0, 1, 0), V(0, 0, 1)].map { pose.rotation.act($0) }
        switch shape.geometry {
        case .box(let h):
            axes = xyz
            edges = xyz
            half = h
            radius = nil
        case .cylinder(let r, let h, _):
            var normals = [xyz[2]]
            var directions = [xyz[2]]
            for i in 0..<32 {
                let theta = Double(i) * Double.pi / 32
                normals.append(xyz[0] * cos(theta) + xyz[1] * sin(theta))
                directions.append(xyz[1] * cos(theta) - xyz[0] * sin(theta))
            }
            axes = normals
            edges = directions
            half = V(r, r, h)
            radius = r
        default: return nil
        }
    }

    func extent(_ n: V) -> Double {
        if let radius {
            let vertical = min(1, abs(simd_dot(n, axes[0])))
            let radial = sqrt(max(0, 1 - vertical * vertical))
            if radial < 1e-10 { return half.z }
            let x = simd_dot(n, axes[1])
            let y = simd_dot(n, edges[1])
            let step = Double.pi / 32
            let angle = abs(atan2(y, x).remainder(dividingBy: step))
            return vertical * half.z + radial * radius * cos(step / 2 - angle) / cos(step / 2)
        }
        return (0..<3).reduce(0.0) { $0 + half[$1] * abs(simd_dot(n, axes[$1])) }
    }

    func intersects(_ other: Self) -> Bool {
        let delta = other.center - center
        func separated(_ n: V) -> Bool {
            abs(simd_dot(n, delta)) >= extent(n) + other.extent(n) - Self.tolerance
        }
        if axes.contains(where: separated) || other.axes.contains(where: separated) { return false }
        for a in edges {
            for b in other.edges {
                let axis = simd_cross(a, b)
                if simd_length_squared(axis) > 1e-16 && separated(simd_normalize(axis)) { return false }
            }
        }
        return true
    }

    func surface(at point: V) -> Double? {
        var low = -Double.infinity
        var high = Double.infinity
        let offset = V(point.x, point.y, 0) - center
        for (i, n) in axes.enumerated() {
            let d = simd_dot(offset, n)
            let h = radius == nil ? half[i] : (i == 0 ? half.z : half.x)
            if abs(n.z) < 1e-10 {
                if abs(d) > h { return nil }
            } else {
                let a = (-h - d) / n.z
                let b = (h - d) / n.z
                low = max(low, min(a, b))
                high = min(high, max(a, b))
            }
        }
        return high >= low ? high : nil
    }
}

extension SceneEntity {
    fileprivate var solids: [Solid] {
        guard kind != .robot, model.bodies.count == 1, let joint = model.joints.first else { return [] }
        var motion = ScenePose()
        if let q = joint.position, q.count == 7 {
            motion = ScenePose(
                position: SIMD3(q[0], q[1], q[2]), rotation: simd_quatd(ix: q[3], iy: q[4], iz: q[5], r: q[6]))
        }
        let body = placement * joint.parentFrame * motion * joint.childFrame.inverse
        return model.shapes.compactMap { Solid($0, root: body) }
    }
}

enum AuthoringGeometry {
    static func validate(_ item: SceneEntity, in scene: EditorScene) throws {
        let parts = item.solids
        guard !parts.isEmpty else { throw ViewerError.load("This object has no supported collision geometry.") }
        for part in parts where part.center.z - part.extent(SIMD3(0, 0, 1)) < -Solid.tolerance {
            throw ViewerError.load("\(item.name) crosses the floor. Raise its bottom height to 0 mm or higher.")
        }
        for other in scene.entities where other.id != item.id && other.kind != .robot {
            for obstacle in other.solids where parts.contains(where: { $0.intersects(obstacle) }) {
                let detail = obstacle.name.isEmpty ? "" : " · " + obstacle.name
                throw ViewerError.load(
                    "\(item.name) intersects \(other.name)\(detail). Change the position, height or rotation. The previous pose is unchanged."
                )
            }
        }
    }

    static func destination(_ point: SIMD3<Double>, on surface: SceneEntity?) throws -> SIMD3<Double> {
        guard let surface else { return point }
        // Resolve the physics surface at the clicked XY, not a decorative mesh or the rim's bounding box.
        guard let z = surface.solids.compactMap({ $0.surface(at: point) }).max() else {
            throw ViewerError.load("Choose a physical surface on \(surface.name).")
        }
        return SIMD3(point.x, point.y, z)
    }
}
