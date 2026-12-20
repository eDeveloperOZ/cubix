import Foundation
import Scene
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

        init(_ item: SceneEntity, poses: [ScenePose]) throws {
            entity = item
            guard
                poses.allSatisfy({ simd_length($0.position).isFinite && simd_length($0.rotation.vector).isFinite })
            else {
                throw ViewerError.load("Invalid start pose on \(item.name).")
            }
            var physical = [Solid]()
            var covered = Set<Int>()
            for shape in item.model.shapes where !shape.isEditorFloor {
                if let i = shape.body, !poses.indices.contains(i) {
                    throw ViewerError.load("Missing collision body.")
                }
                let frame = shape.body.map { poses[$0] } ?? item.placement
                if let solid = Solid(shape, root: frame) {
                    physical.append(solid)
                    if let i = shape.body { covered.insert(i) }
                } else if shape.geometry != .plane {
                    throw ViewerError.load("Cannot check \(item.name) · \(shape.geometry.name) at Start.")
                }
            }
            solids = physical
            var extra = [GuardMesh]()
            if item.kind == .robot {
                for visual in item.model.visuals {
                    guard let i = visual.body, !covered.contains(i), case .mesh(let mesh) = visual.geometry else {
                        continue
                    }
                    guard poses.indices.contains(i) else { throw ViewerError.load("Missing visual body.") }
                    extra.append(GuardMesh(mesh, frame: poses[i] * visual.pose, link: item.model.bodies[i].name))
                }
            }
            meshes = extra
        }

        func contact(with other: Instance) -> String? {
            for part in solids {
                for obstacle in other.solids where part.intersects(obstacle) {
                    return [part.name, obstacle.name].filter { !$0.isEmpty }.joined(separator: " / ")
                }
            }
            // Decorative mounting flanges can extend below the mounting plane.
            // Only use fallback meshes against props, never the mounting table.
            if other.entity.kind != .table {
                for mesh in meshes where other.solids.contains(where: mesh.intersects) { return mesh.link }
            }
            if entity.kind != .table {
                for mesh in other.meshes where solids.contains(where: mesh.intersects) { return mesh.link }
            }
            return nil
        }
    }

    static func validate(
        _ scene: EditorScene, replacing item: SceneEntity? = nil,
        actual: [ScenePose]? = nil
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
                    throw ViewerError.load("\(a.entity.name) crosses the floor. Raise it in Build.")
                }
            }
            for b in instances.dropFirst(i + 1) {
                if let item, item.id != a.entity.id && item.id != b.entity.id { continue }
                if let info = a.contact(with: b) {
                    let detail = info.isEmpty ? "" : " (\(info))"
                    let movable =
                        a.entity.kind == .table || (a.entity.kind == .robot && b.entity.kind == .object) ? b : a
                    throw ViewerError.load(
                        "\(a.entity.name) intersects \(b.entity.name)\(detail). Move \(movable.entity.name) clear in Build before running."
                    )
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
            for mesh in arm.meshes {
                for prop in objects where prop.solids.contains(where: mesh.intersects) {
                    return
                        "\(prop.entity.name) overlaps \(arm.entity.name) · \(mesh.link). This link has no physics collider. Stop to restore Start."
                }
            }
        }
        return nil
    }

    static func checkReset(_ scene: EditorScene, _ session: SimulationSession) throws {
        let poses = session.bodyPoses()
        let map = session.content.solverBodyOfDescriptionBody
        let n = scene.entities.reduce(0) { $0 + $1.model.bodies.count }
        let stride = session.bodiesPerWorld
        guard stride > 0, map.count >= n, poses.count == session.worlds * stride,
            map.prefix(n).allSatisfy({ (0..<stride).contains($0) })
        else {
            throw ViewerError.load("Could not verify every starting body.")
        }
        for w in 0..<session.worlds {
            let frames = map.prefix(n).map { i in
                let t = poses[w * stride + i]
                return ScenePose(
                    position: V(t.position),
                    rotation: simd_quatd(vector: SIMD4<Double>(t.rotation.vector)).normalized)
            }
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

// Guard the real surface of links that have no physics shape. Bounds are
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
        guard part.rounded == nil else { return false }
        let half = V(part.extent(V(1, 0, 0)), part.extent(V(0, 1, 0)), part.extent(V(0, 0, 1)))
        let lo = part.center - half
        let hi = part.center + half
        if (high - lo).min() <= Solid.tolerance || (hi - low).min() <= Solid.tolerance { return false }
        var crossings = 0
        let ray = V(1, 0.3218, 0.1217)
        for index in triangles {
            guard Int(index.max()) < points.count else { return true }
            let a = points[Int(index.x)]
            let b = points[Int(index.y)]
            let c = points[Int(index.z)]
            let lower = simd_min(a, simd_min(b, c))
            let upper = simd_max(a, simd_max(b, c))
            if (upper - lo).min() > 0 && (hi - lower).min() > 0 && clips(a, b, c, part) { return true }
            // Odd/even ray test also catches a small prop entirely inside a closed mesh.
            let e = b - a
            let f = c - a
            let p = simd_cross(ray, f)
            let det = simd_dot(e, p)
            if abs(det) < 1e-15 { continue }
            let t = part.center - a
            let u = simd_dot(t, p) / det
            if u < 0 || u > 1 { continue }
            let q = simd_cross(t, e)
            let v = simd_dot(ray, q) / det
            if v >= 0 && u + v <= 1 && simd_dot(f, q) / det > 0 { crossings += 1 }
        }
        return !crossings.isMultiple(of: 2)
    }

    private func clips(_ a: V, _ b: V, _ c: V, _ part: Solid) -> Bool {
        var polygon = [a - part.center, b - part.center, c - part.center]
        for (i, axis) in part.axes.enumerated() {
            let bound =
                (part.radius == nil ? part.half[i] : (i == 0 ? part.half.z : part.half.x * cos(.pi / 64)))
                - Solid.tolerance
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
        return true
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
