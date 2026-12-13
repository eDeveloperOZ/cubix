import Foundation

struct PlacementPlan {
    struct Item: Decodable {
        let id: UUID
        let position, rotationDegrees: SIMD3<Double>
        let halfFootprint: SIMD2<Double>
        let support: UUID?
        let boxSize: SIMD3<Double>?
        let fixedBase: Bool?
        let kind: String
        var xy: SIMD2<Double> { SIMD2(position.x, position.y) * 1000 }
    }
    let arm: Item
    let center: [Double], radii: [Double]
    let height: Double
    let seed: UInt32
    let chain: Arm
    let times: [Double]

    init(_ p: Placement, project: Project, folder: URL) throws {
        struct Editor: Decodable { let entities: [Item] }
        struct Model: Decodable {
            struct Joints: Decodable { let label: [String] }
            let joints: Joints
        }
        let decoder = JSONDecoder()
        let entries = try decoder.decode(
            Editor.self, from: Data(contentsOf: project.directory.appendingPathComponent("editor.json"))
        ).entities
        guard let robot = entries.first(where: { $0.id == p.arm }), robot.kind == "robot", robot.fixedBase == true,
            project.names.map({ String($0.split(separator: "/").last ?? "") }) == [
                "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper",
            ],
            let cube = entries.first(where: { $0.id == p.object }), cube.boxSize == SIMD3(repeating: 0.03),
            let bin = entries.first(where: { $0.id == p.destination }), bin.boxSize == nil, bin.kind == "object",
            cube.fixedBase != true, bin.fixedBase != true
        else { throw RuntimeError.invalid("Use the calibrated arm, movable cube and container") }
        let table = entries.first { $0.id == robot.support }
        guard
            [cube, bin, robot].allSatisfy({
                $0.support == robot.support && $0.rotationDegrees == .zero
                    && abs($0.position.z - robot.position.z) <= 1e-6
            }),
            table?.rotationDegrees ?? .zero == .zero
        else { throw RuntimeError.invalid("Use a shared level surface") }
        let file = project.directory.appendingPathComponent(bin.id.uuidString + ".json")
        switch try decoder.decode(Model.self, from: Data(contentsOf: file)).joints.label {
        case ["tray_free"]: height = 0.042
        case ["bowl_free"]: height = 0.066
        default: throw RuntimeError.invalid("Unsupported container")
        }
        let ranges = [p.cubeX, p.cubeY, p.goalX, p.goalY]
        guard ranges.allSatisfy({ (0...50).contains($0) }), (0...999999).contains(p.seed) else {
            throw RuntimeError.invalid("reset range")
        }
        seed = UInt32(p.seed)
        radii = ranges.map(Double.init)
        arm = robot
        center = [cube.xy.x, cube.xy.y, bin.xy.x, bin.xy.y]
        let sizes = [
            cube.halfFootprint * 1000 + SIMD2(radii[0], radii[1]),
            bin.halfFootprint * 1000 + SIMD2(radii[2], radii[3]),
        ]
        func overlap(_ a: Item, _ b: Item, _ margin: SIMD2<Double>) -> Bool {
            abs(a.xy.x - b.xy.x) <= margin.x && abs(a.xy.y - b.xy.y) <= margin.y
        }
        if overlap(cube, bin, sizes[0] + sizes[1]) { throw RuntimeError.invalid("Reset areas overlap") }
        for (i, item) in [cube, bin].enumerated() {
            if let table {
                for j in 0..<2
                where abs(item.xy[j] - table.xy[j]) + sizes[i][j] > table.halfFootprint[j] * 1000 + 1e-5 {
                    throw RuntimeError.invalid("Reset area crosses the table edge")
                }
            }
            for other in entries where ![robot.id, cube.id, bin.id].contains(other.id) && other.kind != "table" {
                if overlap(item, other, sizes[i] + other.halfFootprint * 1000) {
                    throw RuntimeError.invalid("Obstructed reset")
                }
            }
        }
        chain = try decoder.decode(Arm.self, from: Data(contentsOf: folder.appendingPathComponent("arm.json")))
        times = try decoder.decode(
            Transfer.Schedule.self, from: Data(contentsOf: folder.appendingPathComponent("keyframes.json"))
        ).times
    }

    func plan(_ bias: Batch, iteration: Int, vary: Bool) throws -> (Batch, [[Double]], [Batch]) {
        var rng = ResetStream(seed: seed, round: UInt32(iteration))
        var xy = Batch()
        var shifts = [[Double]]()
        var commands = [Batch](repeating: [], count: 248)
        for offset in bias {
            let shift = radii.map { vary ? -$0 + 2 * $0 * rng.uniform() : 0 }
            let point = center.indices.map { center[$0] + shift[$0] - arm.xy[$0 % 2] }
            xy.append(point.map(Float.init))
            shifts.append(shift)
            let frames = try chain.keyframes(point, bias: offset, release: height)
            let plan = Transfer.interpolate(frames, times: times, fps: 30)
            guard plan.count == commands.count else { throw RuntimeError.invalid("placement schedule") }
            for i in commands.indices { commands[i].append(plan[i]) }
        }
        return (xy, shifts, commands)
    }
}
