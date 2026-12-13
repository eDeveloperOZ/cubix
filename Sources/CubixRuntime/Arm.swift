import Foundation
import simd

/// Calibrated revolute chain for the SO-101 preset. Link frames and travel
/// are read from the same MJCF used by the reference planner at build time.
public struct Arm: Decodable {
    struct Link: Decodable {
        let position: SIMD3<Double>
        let quaternion: SIMD4<Double>  // MJCF wxyz
        let limits: [Double]
    }
    let links: [Link]

    func error(_ angles: [Double], _ target: SIMD3<Double>) -> [Double] {
        var p = SIMD3<Double>.zero
        var r = simd_quatd(real: 1, imag: .zero)
        for (link, theta) in zip(links, angles) {
            p += r.act(link.position)
            let q = link.quaternion
            r = r * simd_quatd(real: q.x, imag: SIMD3(q.y, q.z, q.w)).normalized
            r = r * simd_quatd(angle: theta, axis: SIMD3(0, 0, 1))
        }
        let pinch = p + r.act(SIMD3(0.007, -0.00022, -0.091))
        let delta = (pinch - target) * 10
        let up = r.act(SIMD3(0, 0, 1)) - SIMD3(0, 0, 1)
        let forward = r.act(SIMD3(1, 0, 0)) - SIMD3(1, 0, 0)
        return [delta.x, delta.y, delta.z, up.x, up.y, up.z, forward.x, forward.y, forward.z]
    }

    // Damped Gauss-Newton with projected joint limits and decreasing cost.
    private func solve(_ target: SIMD3<Double>, seed: [Double]) throws -> [Double] {
        var q = seed
        var damping = 0.0
        func dot(_ a: [Double], _ b: [Double]) -> Double { zip(a, b).reduce(0) { $0 + $1.0 * $1.1 } }
        for _ in 0..<80 {
            let residual = error(q, target)
            let cost = dot(residual, residual)
            if cost < 1e-20 { break }
            var jacobian = [[Double]]()
            for j in q.indices {
                var point = q
                point[j] += (q[j] < 0 ? -1 : 1) * sqrt(Double.ulpOfOne) * max(1, abs(q[j]))
                let h = point[j] - q[j]
                let perturbed = error(point, target)
                jacobian.append(residual.indices.map { (perturbed[$0] - residual[$0]) / h })
            }
            var system = jacobian.map { a in jacobian.map { dot(a, $0) } + [-dot(a, residual)] }
            // Coleman–Li scaling in joint coordinates. Match the bounded
            // reference solver's gradient tolerance before rounding keyframes.
            var optimality = 0.0
            for i in q.indices {
                let descent = system[i][5]
                let bound = links[i].limits[descent > 0 ? 1 : 0]
                let distance = max(abs(bound - q[i]), 1e-12)
                optimality = max(optimality, abs(descent) * distance)
                system[i][i] += (abs(descent) + damping) / distance
            }
            if optimality < 1e-8 { break }
            // Positive definite normal equations, five joints in this preset.
            for i in q.indices {
                let pivot = system[i][i]
                for k in i...5 { system[i][k] /= pivot }
                for j in q.indices where j != i {
                    let factor = system[j][i]
                    for k in i...5 { system[j][k] -= system[i][k] * factor }
                }
            }
            let candidate = q.indices.map { j in
                min(links[j].limits[1], max(links[j].limits[0], q[j] + system[j][5]))
            }
            let trial = error(candidate, target)
            let next = dot(trial, trial)
            if next < cost {
                q = candidate
                if cost - next < 1e-18 { break }
                damping *= 0.2
            } else {
                damping = max(0.001, damping * 10)
                if damping > 1e8 { break }
            }
        }
        let e = error(q, target)
        guard e.prefix(3).reduce(0, { $0 + $1 * $1 }) <= 0.025 * 0.025,
            e.dropFirst(3).reduce(0, { $0 + $1 * $1 }) <= 0.06 * 0.06
        else {
            throw RuntimeError.invalid("Target out of reach. Move the objects closer to the arm")
        }
        return q
    }

    public func keyframes(_ point: [Double], bias: [Float], release: Double) throws -> [[Double]] {
        guard point.count == 4, bias.count == 2, links.count == 5 else {
            throw RuntimeError.invalid("arm geometry")
        }
        let x = point[0] / 1000
        let y = point[1] / 1000
        let u = (point[2] + Double(bias[0])) / 1000
        let v = (point[3] + Double(bias[1])) / 1000
        let up = try solve(SIMD3(x, y, 0.084), seed: [0, 0, 0, 1.45, 0])
        let outside = try solve(SIMD3(x - 0.009, y, 0.06), seed: up)
        let beside = try solve(SIMD3(x - 0.009, y, 0.0166), seed: outside)
        let grip = try solve(SIMD3(x, y, 0.0166), seed: up)
        let carry = try solve(SIMD3(u, v, 0.084), seed: up)
        let drop = try solve(SIMD3(u, v, release), seed: carry)
        let neutral = [Double](repeating: 0, count: 5)
        let poses = [
            neutral, neutral, outside, beside, grip, grip, grip, up, up, carry, drop, drop, drop, carry, carry,
        ]
        return poses.enumerated().map { i, row in
            let jaw = i == 0 ? 0.0 : (5...10).contains(i) ? -0.16 : 0.70
            return row.map { ($0 * 1e8).rounded(.toNearestOrEven) / 1e8 } + [jaw]
        }
    }
}
