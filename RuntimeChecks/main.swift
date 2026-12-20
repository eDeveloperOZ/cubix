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

if CommandLine.arguments.count == 3, CommandLine.arguments[1] == "--golden" {
    struct Golden: Decodable {
        struct ResetCase: Decodable {
            let seed, round: UInt32
            let values: [Double]
        }
        struct ChunkCase: Decodable {
            let joints, chunk_size: Int
            let decay: Double
            let chunks: [[[Float]]]
            let expected: [[Float]]
        }
        struct RelativeCase: Decodable {
            struct Tol: Decodable {
                let mm: Double
                let degrees: Double?
                let require_contact: Bool
            }
            let tolerances: [Tol]
            let hold: Int
            let frames: [[[Float]]]
            let expected_success: [Bool]
            let expected_reward: [Float]
        }
        struct StageCase: Decodable {
            struct Spec: Decodable {
                let name: String
                let target_index, min_hold: Int
                let hold_until_end: Bool
                let mm: Double
                let degrees: Double?
                let require_contact: Bool
            }
            let stages: [Spec]
            let hold: Int
            let frames: [[[Float]]]
            let expected_success: [Bool]
            let expected_reward: [Float]
            let expected_completed: [Int]
        }
        struct LifecycleCase: Decodable {
            struct Step: Decodable {
                let rewards: [Float]
                let terminated: [Bool]
                let successes: [Bool]
                let expected_truncated: [Bool]
                let expected_reset_mask: [Bool]
            }
            let worlds, max_steps: Int
            let steps: [Step]
            let expected_total_completed, expected_total_successes: Int
        }
        struct SplitCase: Decodable {
            let total: Int
            let seed: UInt32
            let validation_ratio, held_out_ratio: Double
            let train, validation, held_out: [Int]
        }
        struct RGBFrameCase: Decodable {
            let seed: UInt32
            let sample_indices: [Int]
            let expected_bytes: [UInt8]
        }
        struct PlacementPlanCase: Decodable {
            struct LayoutRow: Decodable {
                let id: String
                let cubeXMM, cubeYMM, binXMM, binYMM: Double
                let recovery: Bool
                let perturbStart, perturbDuration: Int
                let perturbRad: [Float]
            }
            let train_count, recovery_count, held_out_count: Int
            let seed: UInt32
            let container: String
            let cube_half_range_mm: [Double]
            let bin_half_range_mm: [Double]
            let min_separation_mm: Double
            let train: [LayoutRow]
            let held_out: [LayoutRow]
        }
        let reset_streams: [ResetCase]
        let action_chunking: ChunkCase
        let relative_poses: RelativeCase
        let multi_stage: StageCase
        let lifecycle: LifecycleCase
        let split_manifest: SplitCase
        let rgb_frame: RGBFrameCase?
        let placement_plan: PlacementPlanCase?
    }

    let url = URL(fileURLWithPath: CommandLine.arguments[2])
    let fixture = try JSONDecoder().decode(Golden.self, from: Data(contentsOf: url))

    for item in fixture.reset_streams {
        var rng = ResetStream(seed: item.seed, round: item.round)
        let got = (0..<item.values.count).map { _ in rng.uniform() }
        precondition(got == item.values, "ResetStream parity mismatch")
    }

    var chunker = try ActionChunkBuffer(
        joints: fixture.action_chunking.joints,
        chunkSize: fixture.action_chunking.chunk_size,
        ensembleDecay: fixture.action_chunking.decay)
    for (i, chunk) in fixture.action_chunking.chunks.enumerated() {
        let actual = try chunker.step(with: chunk)
        let expected = fixture.action_chunking.expected[i]
        precondition(actual.count == expected.count, "ActionChunkBuffer width mismatch")
        for j in actual.indices {
            precondition(abs(actual[j] - expected[j]) < 1e-5, "ActionChunkBuffer parity mismatch at step \(i)")
        }
    }

    let relTols = try fixture.relative_poses.tolerances.map {
        try RelativePoseTolerance(mm: $0.mm, degrees: $0.degrees, requireContact: $0.require_contact)
    }
    let relScores = try ManipulationObjective.scoreRelative(
        fixture.relative_poses.frames, tolerances: relTols, hold: fixture.relative_poses.hold)
    precondition(relScores.map(\.success) == fixture.relative_poses.expected_success, "Relative success mismatch")
    for (a, b) in zip(relScores.map(\.reward), fixture.relative_poses.expected_reward) {
        precondition(abs(a - b) < 1e-4, "Relative reward mismatch: \(a) vs \(b)")
    }

    let stageGoals = try fixture.multi_stage.stages.map {
        try StageGoal(
            name: $0.name, targetIndex: $0.target_index,
            tolerance: RelativePoseTolerance(mm: $0.mm, degrees: $0.degrees, requireContact: $0.require_contact),
            minHold: $0.min_hold, holdUntilEnd: $0.hold_until_end)
    }
    let stageScores = try ManipulationObjective.scoreStages(
        fixture.multi_stage.frames, stages: stageGoals, hold: fixture.multi_stage.hold)
    precondition(stageScores.map(\.success) == fixture.multi_stage.expected_success, "Stage success mismatch")
    precondition(
        stageScores.map(\.stagesCompleted) == fixture.multi_stage.expected_completed, "Stage completed mismatch")
    for (a, b) in zip(stageScores.map(\.reward), fixture.multi_stage.expected_reward) {
        precondition(abs(a - b) < 1e-4, "Stage reward mismatch: \(a) vs \(b)")
    }

    var life = try WorldLifecycle(worlds: fixture.lifecycle.worlds, maxSteps: fixture.lifecycle.max_steps)
    for step in fixture.lifecycle.steps {
        let outcome = try life.record(
            rewards: step.rewards, terminated: step.terminated, successes: step.successes)
        precondition(outcome.truncated == step.expected_truncated, "Lifecycle truncated mismatch")
        precondition(outcome.resetMask == step.expected_reset_mask, "Lifecycle resetMask mismatch")
        try life.applyReset(mask: outcome.resetMask)
    }
    precondition(life.totalCompleted == fixture.lifecycle.expected_total_completed, "Lifecycle totalCompleted mismatch")
    precondition(life.totalSuccesses == fixture.lifecycle.expected_total_successes, "Lifecycle totalSuccesses mismatch")

    let split = try SplitManifest(
        total: fixture.split_manifest.total, seed: fixture.split_manifest.seed,
        validationRatio: fixture.split_manifest.validation_ratio,
        heldOutRatio: fixture.split_manifest.held_out_ratio)
    precondition(split.train == fixture.split_manifest.train, "Split train mismatch")
    precondition(split.validation == fixture.split_manifest.validation, "Split validation mismatch")
    precondition(split.heldOut == fixture.split_manifest.held_out, "Split heldOut mismatch")

    if let rgbCase = fixture.rgb_frame {
        var bgra = [UInt8](repeating: 0, count: 360 * 2560)
        var rng = ResetStream(seed: rgbCase.seed, round: 0)
        for i in bgra.indices {
            bgra[i] = UInt8(min(255, Int(rng.uniform() * 256.0)))
        }
        var frameSensor = RGBFrame()
        let out = try frameSensor.observe(bgra: bgra, stride: 2560)
        precondition(out.count == RGBFrame.byteCount, "RGBFrame byteCount mismatch")
        let sampled = rgbCase.sample_indices.map { out[$0] }
        precondition(sampled == rgbCase.expected_bytes, "RGBFrame golden parity mismatch")
    }

    if let planCase = fixture.placement_plan {
        let generated = try PlacementBenchmarkPlan.generate(
            trainCount: planCase.train_count,
            recoveryCount: planCase.recovery_count,
            heldOutCount: planCase.held_out_count,
            seed: planCase.seed,
            container: planCase.container,
            cubeHalfRangeMM: (planCase.cube_half_range_mm[0], planCase.cube_half_range_mm[1]),
            binHalfRangeMM: (planCase.bin_half_range_mm[0], planCase.bin_half_range_mm[1]),
            minSeparationMM: planCase.min_separation_mm)
        precondition(generated.train.count == planCase.train.count, "PlacementPlan train count mismatch")
        precondition(generated.heldOut.count == planCase.held_out.count, "PlacementPlan heldOut count mismatch")
        for (a, b) in zip(generated.heldOut, planCase.held_out) {
            precondition(
                a.id == b.id && a.cubeXMM == b.cubeXMM && a.cubeYMM == b.cubeYMM
                    && a.binXMM == b.binXMM && a.binYMM == b.binYMM,
                "PlacementPlan heldOut mismatch: \(a.id)")
        }
        for (a, b) in zip(generated.train, planCase.train) {
            precondition(
                a.id == b.id && a.cubeXMM == b.cubeXMM && a.cubeYMM == b.cubeYMM
                    && a.binXMM == b.binXMM && a.binYMM == b.binYMM
                    && a.recovery == b.recovery && a.perturbStart == b.perturbStart
                    && a.perturbDuration == b.perturbDuration && a.perturbRad.count == b.perturbRad.count,
                "PlacementPlan train mismatch: \(a.id)")
            for (pa, pb) in zip(a.perturbRad, b.perturbRad) {
                precondition(abs(pa - pb) < 1e-6, "PlacementPlan recovery rad mismatch")
            }
        }
    }

    print("Golden parity verified across ResetStream, ActionChunkBuffer, Manipulation, Lifecycle, SplitManifest, RGBFrame and PlacementBenchmarkPlan")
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

// DepthGrid, ObservationSchema and MultiCameraObservation
var depthSensor = try DepthGrid(minMeters: 0.1, maxMeters: 1.1)
var depthFrame = [Float](repeating: 0.6, count: 640 * 360)
depthFrame[0] = Float.nan  // should clamp to maxMeters = 1.1
let depthGrid = try depthSensor.observe(depth: depthFrame)
precondition(depthGrid.count == 18 * 32 && abs(depthGrid[1] - 0.5) < 1e-5 && depthGrid[0] > 0.5)
let schema = try ObservationSchema(channels: [
    SensorChannel(id: "joints", kind: .joints, width: 2),
    SensorChannel(id: "depth", kind: .depthGrid, width: 576),
])
let flatObs = try schema.assemble(["joints": [0.1, -0.2], "depth": depthGrid])
let slicedJoints = try schema.slice(flatObs, channel: "joints")
precondition(slicedJoints == [0.1, -0.2])
let multiCam = try MultiCameraObservation(joints: [0.1, -0.2], cameras: ["wrist": image, "fixed": image], simulationTime: 0.5)
precondition(multiCam.cameras.count == 2)
print("DepthGrid, ObservationSchema and MultiCameraObservation passed")

// Relative poses and multi-stage manipulation checks (including near misses)
let flipTol = try RelativePoseTolerance(mm: 15, degrees: 10, requireContact: false)
let stackTol = try RelativePoseTolerance(mm: 12, degrees: nil, requireContact: true)
let okBowl: [Float] = [0, 0, 0.3, 4, 2, 0.05, 1]
let farBowl: [Float] = [0, 0, 0.3, 4, 170, 0.2, 0]
let okCubeContact: [Float] = [0, 0, 0.04, 3, 0, 0.02, 1]
let okCubeNoContact: [Float] = [0, 0, 0.04, 3, 0, 0.02, 0]
let farCube: [Float] = [0, 0, 0.1, 80, 0, 0.2, 0]
let relFrames: [Batch] = [
    [farBowl + farCube, farBowl + farCube],
    [okBowl + farCube, okBowl + farCube],
    [okBowl + okCubeContact, okBowl + okCubeNoContact],
    [okBowl + okCubeContact, okBowl + okCubeNoContact],
]
let relObjective = Objective.relativePoses([flipTol, stackTol])
let relRes = try relObjective.score(relFrames, hold: 2)
precondition(relRes[0].success && !relRes[1].success && relRes[0].reward > relRes[1].reward)
let stages = try [
    StageGoal(name: "flip_bowl", targetIndex: 0, tolerance: flipTol, minHold: 1, holdUntilEnd: true),
    StageGoal(name: "stack_cube", targetIndex: 1, tolerance: stackTol, minHold: 2, holdUntilEnd: true),
]
let stageRes = try ManipulationObjective.scoreStages(relFrames, stages: stages, hold: 2)
precondition(stageRes[0].success && stageRes[0].stagesCompleted == 2)
precondition(!stageRes[1].success && stageRes[1].contactViolations > 0)
print("Relative-pose, contact predicate and multi-stage manipulation checks passed")

// ActionChunkBuffer temporal ensembling
var buffer = try ActionChunkBuffer(joints: 2, chunkSize: 3, ensembleDecay: 0.5, bounds: [-1...1, -1...1])
let a0 = try buffer.step(with: [[0.2, 0.0], [0.4, 0.2], [0.6, 0.4]])
precondition(abs(a0[0] - 0.2) < 1e-6 && abs(a0[1]) < 1e-6)
let a1 = try buffer.step(with: [[0.5, 0.3], [0.7, 0.5], [0.9, 0.7]])
precondition(a1[0] > 0.4 && a1[0] < 0.5)
buffer.reset()
precondition(buffer.currentStep == 0)
print("ActionChunkBuffer temporal ensembling passed")

// WorldLifecycle per-world resets
var lifecycle = try WorldLifecycle(worlds: 2, maxSteps: 2)
let step1 = try lifecycle.record(rewards: [1.0, 0.5], terminated: [true, false], successes: [true, false])
precondition(step1.resetMask == [true, false] && step1.truncated == [false, false] && lifecycle.totalSuccesses == 1)
try lifecycle.applyReset(mask: step1.resetMask)
let step2 = try lifecycle.record(rewards: [0.2, 0.5], terminated: [false, false], successes: [false, false])
precondition(step2.resetMask == [false, true] && step2.truncated == [false, true] && lifecycle.steps == [1, 2])
print("WorldLifecycle per-world termination and truncation passed")

// SplitManifest and EvaluationReport
let split = try SplitManifest(total: 10, seed: 42, validationRatio: 0.2, heldOutRatio: 0.2)
try split.validate()
let report = try EvaluationReport(experimentID: "exp-check", conditions: [
    ConditionMetrics(name: "original", scores: [Score(success: true, reward: 1.0), Score(success: true, reward: 0.8)]),
    ConditionMetrics(name: "shuffled_rgb", scores: [Score(success: false, reward: -0.2), Score(success: false, reward: -0.4)]),
])
precondition(report.summaryMarkdown().contains("2/2") && report.summaryMarkdown().contains("0/2"))
print("SplitManifest and EvaluationReport passed")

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

var frameSensor = RGBFrame()
let frameBytes = try frameSensor.observe(bgra: pixels, stride: 2600)
precondition(frameBytes.count == RGBFrame.byteCount)
precondition(frameBytes[0] == 3 && frameBytes[1] == 0 && frameBytes.last == 3)
let benchPlan = try PlacementBenchmarkPlan.generate(
    trainCount: 12, recoveryCount: 4, heldOutCount: 6, seed: 42, container: "tray",
    cubeHalfRangeMM: (10, 10), binHalfRangeMM: (4, 4), minSeparationMM: 2.0)
try benchPlan.validate()
precondition(benchPlan.train.filter(\.recovery).count == 4 && benchPlan.heldOut.count == 6)
do {
    _ = try PlacementBenchmarkPlan(
        seed: 42, container: "tray", minSeparationMM: 2.0,
        train: [PlacementLayout(id: "t0", cubeXMM: 215, cubeYMM: -46, binXMM: 215, binYMM: 75)],
        heldOut: [PlacementLayout(id: "h0", cubeXMM: 216, cubeYMM: -46, binXMM: 215, binYMM: 75)])
    preconditionFailure("overlapping placement plan accepted")
} catch RuntimeError.invalid {}
print("RGBFrame and PlacementBenchmarkPlan passed")

