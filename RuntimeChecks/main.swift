import CubixRuntime
import Foundation

if CommandLine.arguments.dropFirst().first == "--pixels" {
    let bytes = Array(FileHandle.standardInput.readDataToEndOfFile())
    var sensor = RGBGrid()
    var timings = [Double]()
    var output = [Float]()
    for step in 0..<105 {
        let start = ProcessInfo.processInfo.systemUptime
        output = try sensor.observe(bgra: bytes, stride: 2560)
        let ms = (ProcessInfo.processInfo.systemUptime - start) * 1000
        if step >= 5 { timings.append(ms) }
        if step != 104 { output = [] }
    }
    timings.sort()
    FileHandle.standardError.write(Data("Swift p50 p95 ms \(timings[49]) \(timings[94])\n".utf8))
    output.withUnsafeBytes { FileHandle.standardOutput.write(Data($0)) }
    exit(0)
}

struct Hold: JointController {
    func commands(_ positions: Batch, goals: Batch) -> Batch { positions }
}
let hold = Hold().commands([[0], [1]], goals: [[1], [1]])
let task = Objective.joints(goals: [[1], [1]], tolerance: 0.05)
let results = try task.score([hold, hold, [[1], [1]]], hold: 2)
precondition(!results[0].success && results[0].reward == -0.5 && results[1].success)
let goal = PoseTolerance(mm: 10, degrees: 5)
let pose = Objective.poses([goal, goal])
let close: [Float] = [0, 0, 0, 10, 5, 0]
let miss: [Float] = [0, 0, 0, 10, 5.01, 0]
let scores = try pose.score(
    [[miss + miss, miss + miss], [close + miss, miss + close], [close + close, close + close]], hold: 1)
precondition(scores[0].success && !scores[1].success)
var camera = RGBGrid()
var pixels = [UInt8](repeating: 0, count: 360 * 2600)
pixels[2] = 255
pixels[pixels.count - 44] = 255
let image = try camera.observe(bgra: pixels, stride: 2600)
precondition(image.first == 0.0025 && image.last == 0.0025 && image[1] == 0)
print("Controller, hold, ordered arrivals and padded BGRA passed")
let observation = try CameraObservation(joints: [0, 0.25], bgra: pixels, stride: 2600, sensor: &camera)
precondition(observation.joints == [0, 0.25] && observation.features == image)
precondition(observation.rgb.count == 640 * 360 * 3)
precondition(observation.rgb.prefix(3) == [255, 0, 0] && observation.rgb.suffix(3) == [0, 0, 255])
for (joints, bytes, stride) in [([Float.nan], pixels, 2600), ([], pixels, 2600),
                                ([0], pixels, 0), ([0], pixels + [0], 2600)] {
    do {
        _ = try CameraObservation(joints: joints, bgra: bytes, stride: stride, sensor: &camera)
        preconditionFailure("malformed camera observation")
    } catch RuntimeError.invalid {}
}
print("Camera channel order, padding, top row and input checks passed")
var reset = ResetStream(seed: 42, round: 1)
let actual = (0..<4).map { _ in reset.uniform() }
let expected = [0.7935026873922878, 0.24595865734140498, 0.40442633394152905, 0.6327551812452089]
precondition(actual == expected)
print("Reset stream matches NumPy")

if CommandLine.arguments.count == 2 {
    let root = URL(fileURLWithPath: CommandLine.arguments[1])
    let arm = try JSONDecoder().decode(Arm.self, from: Data(contentsOf: root.appendingPathComponent("arm.json")))
    for round in 0...4 {
        var rng = ResetStream(seed: 42, round: UInt32(round))
        for _ in 0..<4 {
            let pt = [215.0, -46, 215, 75].map { $0 + rng.uniform() * 16 - 8 }
            for release in [0.042, 0.066] {
                print(
                    String(
                        data: try JSONEncoder().encode(
                            [pt, [release]] + arm.keyframes(pt, bias: [0, 0], release: release)), encoding: .utf8)!
                )
            }
        }
    }
}
let merged = try mergeRollouts([[[0], [1], [3], [4]], [[2], [5]]], horizon: 2)
precondition(merged == [[0], [1], [2], [3], [4], [5]])
print("Time-major training order passed")
