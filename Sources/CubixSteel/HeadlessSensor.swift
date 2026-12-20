import Foundation
import Scene
import Solver
import SteelViewer
import SteelViewerRender
import simd

extension SceneDescription {
    // Configure the reset state once. Repeated session resets use the same
    // authored free joint, never the last pose of the previous rollout.
    mutating func placeFreeBody(_ name: String, relativeTo base: String, xyMM: SIMD2<Double>) throws -> ScenePose {
        guard simd_length(xyMM).isFinite, let fixed = body(named: base), let body = body(named: name),
              let root = joints.first(where: { $0.child == fixed && $0.parent == nil && $0.kind == .fixed }),
              let index = joints.firstIndex(where: { $0.child == body && $0.parent == nil && $0.kind == .free }),
              var q = joints[index].position, q.count == 7 else { throw RuntimeError.invalid("fixed base and free object required") }
        let origin = root.parentFrame * root.childFrame.inverse
        let z = origin.inverse.act(SIMD3(q[0], q[1], q[2])).z
        let p = origin.act(SIMD3(xyMM.x / 1000, xyMM.y / 1000, z))
        guard simd_length(SIMD3<Float>(p)).isFinite else { throw RuntimeError.invalid("free object position") }
        for i in 0..<3 { q[i] = p[i] }
        joints[index].position = q
        return origin
    }
}

struct FixedSensorCamera: Codable {
    let id: String
    let eye, target: SIMD3<Float>
    let verticalFOV: Float
}

// The observer owns its stage. No window, spectator camera or second solver.
@MainActor
final class HeadlessSensor {
    let camera: FixedSensorCamera
    private let capture: HeadlessCapture
    private var grid = RGBGrid()

    init(session: SimulationSession, cameras: [FixedSensorCamera], id: String) throws {
        guard session.worlds == 1, !id.isEmpty, Set(cameras.map(\.id)).count == cameras.count,
              let camera = cameras.first(where: { $0.id == id }),
              (1..<180).contains(camera.verticalFOV),
              simd_length(camera.eye - camera.target).isFinite,
              hypot(camera.eye.x - camera.target.x, camera.eye.y - camera.target.y) > 0.0001 else { throw RuntimeError.invalid("fixed camera") }
        self.camera = camera
        let stage = try ViewerStage.session(session, of: session.content, playing: false, drawsCollision: false)
        capture = HeadlessCapture(stage: stage, width: 640, height: 360)
    }

    func observe(poses: [Transform], joints: [Float]) throws -> CameraObservation {
        let stage = capture.stage
        try stage.player.renderScene.update(poses: poses)
        let offset = stage.player.renderScene.worldOffsets[0]
        stage.renderer.verticalFieldOfView = camera.verticalFOV
        stage.renderer.setCamera(position: camera.eye + offset, target: camera.target + offset, up: SIMD3(0, 0, 1))
        let image = try capture.render()
        return try CameraObservation(joints: joints, bgra: image.pixels, stride: image.bytesPerRow, sensor: &grid)
    }
}

/// Synchronized multi-camera offscreen sensor rendering multiple fixed viewpoints
/// against the exact same pre-action pose snapshot without advancing the solver.
@MainActor
final class MultiCameraHeadlessSensor {
    let cameras: [FixedSensorCamera]
    private let capture: HeadlessCapture
    private var grid = RGBGrid()

    init(session: SimulationSession, cameras: [FixedSensorCamera], ids: [String]) throws {
        guard session.worlds == 1, !ids.isEmpty, Set(ids).count == ids.count,
            Set(cameras.map(\.id)).count == cameras.count
        else { throw RuntimeError.invalid("multi-camera selection") }
        let selected = try ids.map { id -> FixedSensorCamera in
            guard let camera = cameras.first(where: { $0.id == id }),
                (1..<180).contains(camera.verticalFOV),
                simd_length(camera.eye - camera.target).isFinite,
                hypot(camera.eye.x - camera.target.x, camera.eye.y - camera.target.y) > 0.0001
            else { throw RuntimeError.invalid("fixed camera " + id) }
            return camera
        }
        self.cameras = selected
        let stage = try ViewerStage.session(session, of: session.content, playing: false, drawsCollision: false)
        capture = HeadlessCapture(stage: stage, width: 640, height: 360)
    }

    func observe(poses: [Transform], joints: [Float], simulationTime: Double) throws -> MultiCameraObservation {
        let stage = capture.stage
        try stage.player.renderScene.update(poses: poses)
        let offset = stage.player.renderScene.worldOffsets[0]
        var views = [String: [Float]]()
        for camera in cameras {
            stage.renderer.verticalFieldOfView = camera.verticalFOV
            stage.renderer.setCamera(position: camera.eye + offset, target: camera.target + offset, up: SIMD3(0, 0, 1))
            let image = try capture.render()
            views[camera.id] = try grid.observe(bgra: image.pixels, stride: image.bytesPerRow)
        }
        return try MultiCameraObservation(joints: joints, cameras: views, simulationTime: simulationTime)
    }
}
