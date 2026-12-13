import CoreGraphics
import CryptoKit
import Foundation
import ImageIO
import UniformTypeIdentifiers
import simd

func png(_ rgb: [UInt8], _ url: URL) throws {
    guard let data = CGDataProvider(data: Data(rgb) as CFData),
          let image = CGImage(width: 640, height: 360, bitsPerComponent: 8, bitsPerPixel: 24,
                              bytesPerRow: 640 * 3, space: CGColorSpaceCreateDeviceRGB(),
                              bitmapInfo: [], provider: data, decode: nil, shouldInterpolate: false, intent: .defaultIntent),
          let output = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil)
    else { throw RuntimeError.invalid("PNG output") }
    CGImageDestinationAddImage(output, image, nil)
    guard CGImageDestinationFinalize(output) else { throw RuntimeError.invalid("PNG write") }
}

struct Layout: Decodable {
    let id: String
    let xyMM: SIMD2<Double>
    let reset: [Float]
    let commands: [[Float]]
}

private struct Observation: Encodable {
    let frame: Int
    let time_s: Double
    let image: String
    let q_rad, grid: [Float]
}

private struct Episode: Encodable {
    let label: String
    let frames: [SO101.Measurement]
    let actions_rad: [[Float]]
    let joints = SO101.joints
    let camera: FixedSensorCamera
    let base_mm: SIMD3<Double>
    let steel, scene_sha256, solver: String
    let frame_dt: Float
    let substeps, iterations: Int
    let calibration = "pending"
}

private func write<T: Encodable>(_ value: T, to file: URL) throws {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys]
    try encoder.encode(value).write(to: file, options: .withoutOverwriting)
}

@main
struct SensorCheck {
    static func rejects(_ operation: () throws -> Void) throws {
        do { try operation() }
        catch RuntimeError.invalid { return }
        throw RuntimeError.invalid("accepted invalid test input")
    }

    static func require(_ condition: Bool, _ message: String) throws {
        if !condition { throw RuntimeError.invalid(message) }
    }

    @MainActor static func main() {
        do { try run(CommandLine.arguments) }
        catch {
            FileHandle.standardError.write(Data("Sensor check failed: \(error)\n".utf8))
            exit(1)
        }
    }

    @MainActor static func run(_ args: [String]) throws {
        guard args.count == 6, let index = Int(args[3]), (0...1).contains(index) else {
            throw RuntimeError.invalid("plan, output, layout index, mode, Steel revision")
        }
        let layouts = try JSONDecoder().decode([Layout].self, from: Data(contentsOf: URL(fileURLWithPath: args[1])))
        guard layouts.count == 2, layouts[0].id != layouts[1].id, layouts[0].xyMM != layouts[1].xyMM,
              layouts.allSatisfy({ !$0.id.isEmpty && $0.reset.count == 6 && $0.commands.count == 60 })
        else { throw RuntimeError.invalid("two distinct layouts with 60 commands each") }
        let layout = layouts[index], mode = args[4]
        let root = URL(fileURLWithPath: args[2]).appendingPathComponent("\(mode)-\(index)")
        let scene = URL(fileURLWithPath: "examples/tabletop/scene.xml")
        let digest = SHA256.hash(data: try Data(contentsOf: scene)).map { String(format: "%02x", $0) }.joined()
        let rig = try SO101(scene: scene, cubeXYMM: layout.xyMM)
        let env = rig.environment, session = env.session
        let reset = try env.reset()[0]
        try require(reset == layout.reset, "plan reset does not match measured joints")
        for action in layout.commands { try env.validate([action]) }
        let initialPoses = session.bodyPoses()
        try require(!initialPoses.isEmpty, "reset poses unavailable")
        for bad in [Array(reset.dropLast()), [Float](repeating: .nan, count: 6), [Float](repeating: 100, count: 6)] {
            try rejects { _ = try env.step([bad]) }
        }
        try rejects { _ = try HeadlessSensor(session: session, cameras: [rig.camera], id: "unknown") }
        try rejects { _ = try HeadlessSensor(session: session, cameras: [rig.camera, rig.camera], id: rig.camera.id) }
        try require(session.frame == 0 && session.time == 0, "invalid input advanced physics")
        let commands: [[Float]]
        switch mode {
        case "hold": commands = Array(repeating: reset, count: 60)
        case "pulse":
            var step = reset
            step[0] += 0.03
            commands = (0..<60).map { (10..<30).contains($0) ? step : reset }
        case "motion": commands = layout.commands
        default: throw RuntimeError.invalid("mode")
        }
        var cursor = 0
        let result = try rig.rollout(cameraID: "fixed_table") { input in
            if cursor == 0 { try require(input.joints == reset, "reset") }
            defer { cursor += 1 }
            return commands[cursor]
        }
        try require(cursor == 60 && result.frames.count == 61 && result.observations.count == 61, "timeline")
        let resetAgain = try env.reset()[0]
        let restored = session.bodyPoses()
        try require(resetAgain == reset && session.time == 0 && session.frame == 0 &&
                    initialPoses.count == restored.count && zip(initialPoses, restored).allSatisfy {
                        $0.position == $1.position && $0.rotation.vector == $1.rotation.vector
                    }, "post-motion reset")
        if mode == "pulse" {
            let pan = result.frames.map { $0.q_rad[0] - reset[0] }
            try require(abs(pan[10]) < 0.001 && pan[11] > 0.01 && pan[30] > 0.01 && pan[31] < 0.01,
                        "command k must first affect frame k+1")
        }
        let initial = result.frames[0], terminal = result.frames[60]
        let base = rig.base.position * 1000
        let start = initial.cube_mm - base
        try require(simd_distance(start, SIMD3(layout.xyMM.x, layout.xyMM.y, 15.2)) < 0.001, "base frame")
        let fk = result.frames.map { simd_distance($0.tcp_mm, $0.fk_tcp_mm) }.max()!
        try require(fk < 0.01, "FK discrepancy \(fk) mm")
        let support = result.frames.filter(\.cube_table_contact).count
        try require(support > 0, "no cube/table record")
        let robot = result.frames.filter(\.robot_cube_contact).count
        let table = result.frames.filter(\.robot_table_contact).count
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
        var rows = [Observation]()
        for (i, image) in result.observations.enumerated() {
            let frame = result.frames[i]
            try require(image.joints == frame.q_rad && image.features.count == 1728, "observation alignment")
            let name = String(format: "%03d.png", i)
            try png(image.rgb, root.appendingPathComponent(name))
            rows.append(Observation(frame: i, time_s: frame.time_s, image: name, q_rad: image.joints, grid: image.features))
        }
        let episode = Episode(label: layout.id + "/" + mode, frames: result.frames, actions_rad: result.actions,
                              camera: rig.camera, base_mm: base, steel: args[5], scene_sha256: digest, solver: session.solverPath,
                              frame_dt: session.frameDt, substeps: session.content.substeps, iterations: session.content.options.iterations)
        try write(episode, to: root.appendingPathComponent("episode.json"))
        try write(rows, to: root.appendingPathComponent("observations.json"))
        print(episode.label, "max FK mm", fk, "robot/cube, robot/table, cube/table frames", robot, table, support)
        print("Final TCP and cube mm from base", terminal.tcp_mm - base, terminal.cube_mm - base, "q", terminal.q_rad)
    }
}
