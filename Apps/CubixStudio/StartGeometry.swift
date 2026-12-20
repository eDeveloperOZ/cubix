import Foundation
import Scene
import Solver
import SteelViewer
import simd

// The authored scene is checked before simulation and experiment creation.
// On reset we replace the authored transforms with the actual solver output.
enum StartGeometry {
    typealias V = SIMD3<Double>

    static func poses(_ item: SceneEntity) throws -> [ScenePose] {
        var result = [Int: ScenePose]()
        var pending = item.model.joints.filter { !$0.isLoopClosure }
        while !pending.isEmpty {
            let count = pending.count
            for i in pending.indices.reversed() {
                let joint = pending[i]
                if let parent = joint.parent, result[parent] == nil { continue }
                let base = joint.parent.flatMap { result[$0] } ?? item.placement
                let q = joint.position ?? joint.kind.neutralCoordinates
                guard q.count == joint.kind.coordinateCount, q.allSatisfy(\.isFinite) else {
                    throw ViewerError.load("Check initial joint values on \(item.name).")
                }
                var motion = ScenePose()
                switch joint.kind {
                case .fixed: break
                case .revolute, .prismatic:
                    guard let axis = joint.dofs.first?.axis else {
                        throw ViewerError.load("Missing joint axis on \(item.name).")
                    }
                    if joint.kind == .revolute {
                        motion.rotation = simd_quatd(angle: q[0], axis: simd_normalize(axis))
                    } else {
                        motion.position = axis * q[0]
                    }
                case .free, .distance, .ball:
                    let k = q.count - 4
                    if k == 3 { motion.position = V(q[0], q[1], q[2]) }
                    motion.rotation = simd_quatd(ix: q[k], iy: q[k + 1], iz: q[k + 2], r: q[k + 3]).normalized
                default: throw ViewerError.load("Unsupported start joint on \(item.name) · \(joint.name).")
                }
                result[joint.child] = base * joint.parentFrame * motion * joint.childFrame.inverse
                pending.remove(at: i)
            }
            if pending.count == count { throw ViewerError.load("Check the joint hierarchy of \(item.name).") }
        }
        return try item.model.bodies.indices.map { i in
            guard let body = result[i] else { throw ViewerError.load("Missing body pose on \(item.name).") }
            return body
        }
    }

    struct Instance {
        let entity: SceneEntity
        let solids: [Solid]
        let meshes: [GuardMesh]
        let visualPrimitives: [Solid]

        init(_ item: SceneEntity, poses: [ScenePose]) throws {
            entity = item
            guard
                poses.allSatisfy({ simd_length($0.position).isFinite && simd_length($0.rotation.vector).isFinite })
            else {
                throw ViewerError.load("Invalid start pose on \(item.name).")
            }
            var physical = [Solid]()

            for shape in item.model.shapes where !shape.isEditorFloor {
                if let i = shape.body, !poses.indices.contains(i) {
                    throw ViewerError.load("Missing collision body.")
                }
                let frame = shape.body.map { poses[$0] } ?? item.placement
                if let solid = Solid(shape, root: frame) {
                    physical.append(solid)
                } else if shape.geometry != .plane {
                    throw ViewerError.load("Cannot check \(item.name) · \(shape.geometry.name) at Start.")
                }
            }
            solids = physical
            var extra = [GuardMesh]()
            var primitives = [Solid]()
            for visual in item.model.visuals where item.kind != .table {
                if let i = visual.body, !poses.indices.contains(i) {
                    throw ViewerError.load("Missing visual body.")
                }
                let frame = visual.body.map { poses[$0] } ?? item.placement
                let link = visual.body.map { item.model.bodies[$0].name } ?? item.name
                switch visual.geometry {
                case .mesh(let mesh):
                    extra.append(GuardMesh(mesh, frame: frame * visual.pose, link: link))
                case .shape(let geometry):
                    let shape = SceneDescription.Shape(
                        name: link, body: visual.body, pose: visual.pose, geometry: geometry)
                    if let part = Solid(shape, root: frame) { primitives.append(part) }
                }
            }
            meshes = extra
            visualPrimitives = primitives
        }

        func visualOverlap(_ other: Instance) -> String? {
            guard other.entity.kind != .table else { return nil }
            for mesh in meshes where other.solids.contains(where: mesh.intersects) { return mesh.link }
            for part in visualPrimitives where other.solids.contains(where: part.intersects) { return part.name }
            return nil
        }

        func contact(with other: Instance) -> Bool {
            for part in solids where other.solids.contains(where: part.intersects) { return true }
            // A link may have a small collider on just one end. Always test its
            // visible surfaces too, without turning a hollow mesh into a hull.
            return visualOverlap(other) != nil || other.visualOverlap(self) != nil
        }
    }

    struct Conflict: LocalizedError, CustomStringConvertible {
        let description: String
        var errorDescription: String? { description }
    }

    static func validateEdit(_ scene: EditorScene, replacing item: SceneEntity? = nil, moved: UUID? = nil) throws {
        do { try validate(scene, replacing: item, moved: moved) } catch let error as Conflict {
            throw Conflict(description: "Position unchanged. " + error.description)
        }
    }

    static func validate(
        _ scene: EditorScene, replacing item: SceneEntity? = nil,
        actual: [ScenePose]? = nil, moved: UUID? = nil
    ) throws {
        var offset = 0
        let instances = try scene.entities.map { existing -> Instance in
            let entry = item.flatMap { $0.id == existing.id ? $0 : nil } ?? existing
            let end = offset + entry.model.bodies.count
            defer { offset = end }
            if let actual, actual.count < end { throw ViewerError.load("Incomplete starting body map.") }
            let frames = try actual.map { Array($0[offset..<end]) } ?? poses(entry)
            return try Instance(entry, poses: frames)
        }
        for (i, a) in instances.enumerated() {
            if item == nil || item?.id == a.entity.id {
                for part in a.solids where part.center.z - part.extent(V(0, 0, 1)) < -Solid.tolerance {
                    throw Conflict(description: "\(a.entity.name) crosses the floor. Raise it above the floor.")
                }
            }
            for b in instances.dropFirst(i + 1) {
                if let item, item.id != a.entity.id && item.id != b.entity.id { continue }
                if a.contact(with: b) {
                    let pair = [a.entity, b.entity]
                    let movable =
                        item ?? pair.first(where: { $0.id == moved }) ?? pair.first(where: { $0.kind == .object })
                        ?? a.entity
                    let other = movable.id == a.entity.id ? b.entity : a.entity
                    var advice = "Move \(movable.name) to a clear spot."
                    if movable.boxSize != nil && other.receptacle && other.rotation.act(V(0, 0, 1)).z > 0.999 {
                        advice =
                            "To place \(movable.name) inside, click the flat center of \(other.name), away from the rim."
                    } else if other.kind == .table {
                        advice = "Raise \(movable.name) to the tabletop or choose a clear spot."
                    }
                    throw Conflict(description: "\(movable.name) intersects \(other.name). \(advice)")
                }
            }
        }
    }

    // Preview diagnostics read displayed transforms only. This never creates
    // contacts, modifies dynamics or changes a recorded reward.
    static func previewWarning(_ scene: EditorScene, slots: [Int], displayed: [Transform]) -> String? {
        var index = 0
        var arms = [Instance]()
        var objects = [Instance]()
        for item in scene.entities {
            var frames = [ScenePose]()
            for _ in item.model.bodies {
                guard slots.indices.contains(index), displayed.indices.contains(slots[index]) else { return nil }
                let t = displayed[slots[index]]
                frames.append(
                    ScenePose(
                        position: V(t.position), rotation: simd_quatd(vector: SIMD4<Double>(t.rotation.vector))))
                index += 1
            }
            guard item.kind != .table, let entry = try? Instance(item, poses: frames) else { continue }
            if item.kind == .robot { arms.append(entry) } else { objects.append(entry) }
        }
        for arm in arms {
            for prop in objects {
                if let link = arm.visualOverlap(prop) {
                    return
                        "\(prop.entity.name) overlaps \(arm.entity.name) · \(link). Collision shapes may not cover this surface. Stop to restore Start."
                }
            }
        }
        return nil
    }

    static func checkReset(_ scene: EditorScene, _ session: SimulationSession, _ compiled: CompiledScene) throws {
        let poses = session.bodyPoses()
        let map = session.content.solverBodyOfDescriptionBody
        let n = scene.entities.reduce(0) { $0 + $1.model.bodies.count }
        let stride = session.bodiesPerWorld
        guard stride > 0, map.count >= n, compiled.principalRotation.count >= poses.count,
            poses.count == session.worlds * stride,
            map.prefix(n).allSatisfy({ (0..<stride).contains($0) })
        else {
            throw ViewerError.load("Could not verify every starting body.")
        }
        // Reuse only an exactly identical pose array in this one batch. Body
        // transforms are read and mapped for every world, including the last.
        var last: [ScenePose]?
        for w in 0..<session.worlds {
            let frames = map.prefix(n).map { i in
                let slot = w * stride + i
                let t = compiled.descriptionFramePose(poses[slot], steelBody: slot)
                return ScenePose(
                    position: V(t.position),
                    rotation: simd_quatd(vector: SIMD4<Double>(t.rotation.vector)).normalized)
            }
            if last == frames { continue }
            last = frames
            do { try validate(scene, actual: frames) } catch {
                throw ViewerError.load("World \(w+1) · \(message(error))")
            }
        }
    }

    static func message(_ error: Error) -> String {
        if case ViewerError.load(let text) = error { return text }
        return String(describing: error)
    }

    static func issue(_ scene: EditorScene) -> String? {
        do {
            try validate(scene)
            return nil
        } catch { return message(error) }
    }
}

// Guard the visible surface even on partially covered links. Bounds are
// only a broad phase. Clip each candidate triangle against each separate
// wall or bottom, leaving the void and spaces between links accessible.
struct GuardMesh {
    typealias V = SIMD3<Double>
    let link: String
    let points: [V]
    let triangles: [SIMD3<UInt32>]
    let low, high: V

    init(_ mesh: TriangleMesh, frame: ScenePose, link: String) {
        self.link = link
        triangles = mesh.triangles
        points = mesh.positions.map { frame.position + frame.rotation.act(V($0)) }
        low = points.reduce(V(repeating: .infinity), simd_min)
        high = points.reduce(V(repeating: -.infinity), simd_max)
    }

    func intersects(_ part: Solid) -> Bool {
        let size = V(part.extent(V(1, 0, 0)), part.extent(V(0, 1, 0)), part.extent(V(0, 0, 1)))
        let lo = part.center - size
        let hi = part.center + size
        let eps = Solid.tolerance
        if (high - lo).min() <= eps || (hi - low).min() <= eps { return false }
        for index in triangles {
            guard Int(index.max()) < points.count else { return true }
            let a = points[Int(index.x)]
            let b = points[Int(index.y)]
            let c = points[Int(index.z)]
            let lower = simd_min(a, simd_min(b, c))
            let upper = simd_max(a, simd_max(b, c))
            guard (upper - lo).min() > eps, (hi - lower).min() > eps else { continue }
            if clips(a, b, c, part) { return true }
        }
        // A fully enclosed solid can miss every surface. Test opposing rays and
        // coalesce hits on shared edges, vertices and duplicated STL facets.
        let p = part.center
        guard (p - low).min() > eps, (high - p).min() > eps else { return false }
        let rays = [V(1, 0.3218, 0.1217), V(-0.223, 1, 0.175), V(0.17, -0.145, 1)]
        var votes = 0
        for (i, ray) in rays.enumerated() {
            var hits = [Double]()
            for face in triangles {
                let a = points[Int(face.x)]
                let e = points[Int(face.y)] - a
                let f = points[Int(face.z)] - a
                let cross = simd_cross(ray, f)
                let det = simd_dot(e, cross)
                if abs(det) < 1e-15 { continue }
                let t = p - a
                let u = simd_dot(t, cross) / det
                guard u >= -1e-9, u <= 1 + 1e-9 else { continue }
                let q = simd_cross(t, e)
                let v = simd_dot(ray, q) / det
                if v >= -1e-9 && u + v <= 1 + 1e-9 { hits.append(simd_dot(f, q) / det) }
            }
            var parity = [false, false]
            var previous = -Double.infinity
            for distance in hits.sorted() where distance - previous > 1e-8 {
                parity[distance < 0 ? 0 : 1].toggle()
                previous = distance
            }
            if parity[0] && parity[1] { votes += 1 }
            if votes == 2 { return true }
            if i == 1 && votes == 0 { return false }
        }
        return false
    }

    // Clip against the open interior. For a cylinder, first clip the cap
    // planes, then test the projected polygon against the true disk.
    private func clips(_ a: V, _ b: V, _ c: V, _ part: Solid) -> Bool {
        let eps = Solid.tolerance
        if let radius = part.rounded {
            let axis = part.axes[2] * part.half.z
            return Self.segmentTriangle(part.center - axis, part.center + axis, a, b, c) < radius - eps
        }
        var polygon = [a - part.center, b - part.center, c - part.center]
        for (i, axis) in part.axes.prefix(part.radius == nil ? 3 : 1).enumerated() {
            let bound = (part.radius == nil ? part.half[i] : part.half.z) - eps
            for normal in [axis, -axis] {
                var previous = polygon.last!
                var d = simd_dot(previous, normal) - bound
                var next = [V]()
                for point in polygon {
                    let distance = simd_dot(point, normal) - bound
                    if (distance < 0) != (d < 0) {
                        next.append(previous + (point - previous) * (d / (d - distance)))
                    }
                    if distance < 0 { next.append(point) }
                    previous = point
                    d = distance
                }
                if next.isEmpty { return false }
                polygon = next
            }
        }
        guard let radius = part.radius else { return true }
        let projected = polygon.map { $0 - part.axes[0] * simd_dot($0, part.axes[0]) }
        guard projected.count >= 3 else { return false }
        for i in 1..<(projected.count - 1) {
            if Self.pointTriangle(.zero, projected[0], projected[i], projected[i + 1]) < radius - eps {
                return true
            }
        }
        return false
    }

    private static func pointTriangle(_ p: V, _ a: V, _ b: V, _ c: V) -> Double {
        let n = simd_cross(b - a, c - a)
        let area2 = simd_length_squared(n)
        if area2 > 1e-32 && simd_dot(simd_cross(b - a, p - a), n) >= 0 && simd_dot(simd_cross(c - b, p - b), n) >= 0
            && simd_dot(simd_cross(a - c, p - c), n) >= 0
        {
            return abs(simd_dot(p - a, n)) / sqrt(area2)
        }
        func edge(_ x: V, _ y: V) -> Double {
            let t = simd_dot(p - x, y - x) / max(1e-32, simd_length_squared(y - x))
            return simd_distance(p, x + (y - x) * min(1, max(0, t)))
        }
        return min(edge(a, b), edge(b, c), edge(c, a))
    }

    private static func segmentTriangle(_ x: V, _ y: V, _ a: V, _ b: V, _ c: V) -> Double {
        if x == y { return pointTriangle(x, a, b, c) }
        var lo = 0.0
        var hi = 1.0
        for _ in 0..<48 {
            let d = (hi - lo) / 3
            let left = pointTriangle(x + (y - x) * (lo + d), a, b, c)
            let right = pointTriangle(x + (y - x) * (hi - d), a, b, c)
            if left < right { hi -= d } else { lo += d }
        }
        return pointTriangle(x + (y - x) * ((lo + hi) * 0.5), a, b, c)
    }
}

extension Solid {
    // Distance to the closed primitive. A capsule is a swept sphere. The
    // distance to a convex set along its center segment is convex.
    func distance(_ point: V) -> Double {
        let v = point - center
        if let rounded {
            let z = min(half.z, max(-half.z, simd_dot(v, axes[2])))
            return max(0, simd_length(v - axes[2] * z) - rounded)
        }
        if let radius {
            let z = simd_dot(v, axes[0])
            return hypot(max(0, abs(z) - half.z), max(0, simd_length(v - axes[0] * z) - radius))
        }
        let local = V(simd_dot(v, axes[0]), simd_dot(v, axes[1]), simd_dot(v, axes[2]))
        return simd_length(simd_max(abs(local) - half, .zero))
    }

    func sweptHit(_ other: Solid, _ r: Double) -> Bool {
        if other.distance(center) >= half.z + r - Self.tolerance { return false }
        var lo = -half.z
        var hi = half.z
        for _ in 0..<48 {
            let d = (hi - lo) / 3
            let a = other.distance(center + axes[2] * (lo + d))
            let b = other.distance(center + axes[2] * (hi - d))
            if min(a, b) < r - Self.tolerance { return true }
            if a < b { hi -= d } else { lo += d }
        }
        return false
    }
}
