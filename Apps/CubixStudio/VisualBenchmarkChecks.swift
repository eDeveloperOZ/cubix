import CryptoKit
import Foundation
import MLX
import Scene
import Solver
import SteelViewer
import SteelViewerRender
import simd

private struct VisualBenchmarkSpec: Decodable {
    let plan: PlacementBenchmarkPlan
    let chunkSize: Int
    let baselineChunkSize: Int
    let ensembleDecay: Double
    let baselineSteps: Int
    let visualSteps: Int
    let batchSize: Int
    let seed: UInt64
    let models: [String]
    let evalConditions: [String]
    let saveInputsCount: Int
}

private struct CollectionSummary: Encodable {
    let container: String
    let attempted: Int
    let collected: Int
    let nominalAttempted: Int
    let nominalCollected: Int
    let recoveryAttempted: Int
    let recoveryCollected: Int
    let collectedIDs: [String]
    let recoveryCollectedIDs: [String]
    let failedIDs: [String]
}

private struct ModelTrainingRecord: Encodable {
    let model: String
    let architecture: String
    let cameras: [String]
    let sha256: String
    let finalMSE: Float
    let seconds: Double
    let trainDemos: Int
    let recoveryDemos: Int
}

extension Workspace {
    /// Canonical tabletop fixed overview camera seeing the SO-101 gripper, cube, and receptacle together.
    private static let fixedCameraEye = SIMD3<Float>(0.56, -0.26, 0.72)
    private static let fixedCameraTarget = SIMD3<Float>(0.21, 0.01, 0.32)
    private static let fixedCameraFOV: Float = 42.0

    private static func sha256Hex(of file: URL) throws -> String {
        let data = try Data(contentsOf: file)
        return SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    private static func clampAction(_ raw: [Float], bounds: Batch) throws -> [Float] {
        guard raw.count == bounds.count else { throw RuntimeError.invalid("action width mismatch") }
        var out = [Float](repeating: 0, count: raw.count)
        for j in raw.indices {
            guard raw[j].isFinite else { throw RuntimeError.invalid("nonfinite action") }
            out[j] = Swift.min(bounds[j][1], Swift.max(bounds[j][0], raw[j]))
        }
        return out
    }

    /// Invoked through tests/visual-benchmark.sh inside a disposable run directory.
    /// Executes:
    ///   Phase 1: Automated diverse + recovery demonstration collection (verified physically in Steel Metal)
    ///   Phase 2: Controlled multi-model training on the exact same verified demos (freezing SHA-256 digests)
    ///   Phase 3: Strictly held-out & shuffled-RGB evaluation across all benchmark conditions
    func runVisualBenchmark() throws {
        let fm = FileManager.default
        let specURL = base.appendingPathComponent("benchmark_plan.json")
        let spec = try JSONDecoder().decode(VisualBenchmarkSpec.self, from: Data(contentsOf: specURL))
        try spec.plan.validate()

        let demosDir = base.appendingPathComponent("demos")
        let modelsDir = base.appendingPathComponent("models")
        let evalDir = base.appendingPathComponent("eval")
        try fm.createDirectory(at: demosDir, withIntermediateDirectories: true)
        try fm.createDirectory(at: modelsDir, withIntermediateDirectories: true)
        try fm.createDirectory(at: evalDir, withIntermediateDirectories: true)

        // Build clean SO-101 placement workspace with the requested container (tray or bowl).
        let w = world
        template()
        guard let bowl = editor.scene.entities.first(where: { $0.receptacle }),
            let arm = editor.scene.entities.first(where: { $0.kind == .robot })
        else { throw ViewerError.load("Missing placement fixture") }
        if spec.plan.container == "tray" {
            editor.select(bowl.id)
            try editor.deleteSelection()
            try editor.addObject(w.library.objects[1])
        }
        let projectURL = base.appendingPathComponent("BenchmarkProject")
        try persist(to: projectURL)
        try switchMode("Task")
        try w.choose(.placement)
        let wristID = "wrist_" + arm.id.uuidString
        w.task.observation = wristID
        try w.saveTask()

        guard let exp = w.experiment,
            let planner = exp.planner,
            let placement = w.task.placement,
            let cube = w.cubes.first,
            let bin = w.containers.first,
            let armEntity = w.scene.entities.first(where: { $0.kind == .robot }),
            w.task.horizon == 248,
            w.joints.count == 6
        else { throw ViewerError.load("Benchmark placement setup incomplete") }

        let originalScene = w.scene
        let jointDOFs = w.joints.map(\.id)
        let jointBounds = exp.project.bounds
        let goalVec = w.task.target.map(Float.init)
        let horizon = w.task.horizon
        let hold = w.task.hold

        func startScene(for layout: PlacementLayout) throws -> EditorScene {
            var edited = originalScene
            let cubePos = SIMD3(
                armEntity.position.x + layout.cubeXMM / 1000.0,
                armEntity.position.y + layout.cubeYMM / 1000.0,
                cube.position.z)
            let binPos = SIMD3(
                armEntity.position.x + layout.binXMM / 1000.0,
                armEntity.position.y + layout.binYMM / 1000.0,
                bin.position.z)
            guard edited.configure(
                cube.id, position: cubePos, rotation: cube.rotationDegrees,
                fixed: cube.fixedBase, size: cube.boxSize),
                edited.configure(
                    bin.id, position: binPos, rotation: bin.rotationDegrees,
                    fixed: bin.fixedBase, size: bin.boxSize)
            else { throw ViewerError.load("Invalid layout pose for " + layout.id) }
            return try originalScene.applyingStartPoses(from: edited)
        }

        func applyFixedCamera(on stage: ViewerStage) {
            let offset = stage.player.renderScene.worldOffsets[0]
            stage.renderer.verticalFieldOfView = Self.fixedCameraFOV
            stage.renderer.nearClipDistance = 0.01
            stage.renderer.farClipDistance = 12
            stage.renderer.setCamera(
                position: Self.fixedCameraEye + offset,
                target: Self.fixedCameraTarget + offset,
                up: SIMD3<Float>(0, 0, 1))
        }

        struct RolloutResult {
            let states: Batch         // [249, 6]
            let actions: Batch        // [248, 6] (recorded training label or policy command)
            let executed: Batch       // [248, 6] (physically applied command)
            let samples: Batch        // [249, 9]
            let score: Score
            let wristGrid: Batch      // [248, 1728] Float32 (when captured)
            let wristFrames: [UInt8]  // [248 * 45 * 80 * 3] UInt8 (when captured)
            let fixedFrames: [UInt8]  // [248 * 45 * 80 * 3] UInt8 (when captured)
        }

        func runSimulation(
            layout: PlacementLayout,
            captureWristGrid: Bool,
            captureWristFrame: Bool,
            captureFixedFrame: Bool,
            stepPolicy: (_ step: Int, _ q: [Float], _ grid: [Float], _ wrist: [UInt8], _ fixed: [UInt8]) throws -> (executed: [Float], recorded: [Float])
        ) throws -> RolloutResult {
            let sceneForLayout = try startScene(for: layout)
            var probe: PlacementProbe?
            var compiled: CompiledScene?
            var content = try SimulationContent.description(sceneForLayout.description, worlds: 1) { model in
                compiled = model
                probe = try PlacementProbe(sceneForLayout, placement, model)
                return try JointDriver(jointDOFs, model)
            }
            guard let probe, let compiled, let driver = content.controller as? JointDriver else {
                throw ViewerError.load("Missing placement probe or driver")
            }
            try probe.reset(&content, shifts: [[0, 0, 0, 0]])
            let session = try SimulationSession(content: content, backend: .metal)
            try StartGeometry.checkReset(sceneForLayout, session, compiled)

            let needRender = captureWristGrid || captureWristFrame || captureFixedFrame
            let captureStage: ViewerStage?
            let capture: HeadlessCapture?
            let wristView: Viewpoint?
            if needRender {
                let stage = try ViewerStage.session(session, of: content, playing: false, drawsCollision: false)
                captureStage = stage
                capture = HeadlessCapture(stage: stage, width: 640, height: 360)
                let mounted = try Viewpoint.mounted(sceneForLayout, model: compiled, arm: w.library.arm)
                guard let firstMounted = mounted.first else {
                    throw ViewerError.load("Missing mounted wrist camera")
                }
                wristView = firstMounted
            } else {
                captureStage = nil
                capture = nil
                wristView = nil
            }

            var gridSensor = RGBGrid()
            var wristFrameSensor = RGBFrame()
            var fixedFrameSensor = RGBFrame()

            var states = Batch()
            states.reserveCapacity(horizon + 1)
            var actions = Batch()
            actions.reserveCapacity(horizon)
            var executedActions = Batch()
            executedActions.reserveCapacity(horizon)
            var samples = Batch()
            samples.reserveCapacity(horizon + 1)

            var wristGridAll = Batch()
            if captureWristGrid { wristGridAll.reserveCapacity(horizon) }
            var wristFramesAll = [UInt8]()
            if captureWristFrame { wristFramesAll.reserveCapacity(horizon * RGBFrame.byteCount) }
            var fixedFramesAll = [UInt8]()
            if captureFixedFrame { fixedFramesAll.reserveCapacity(horizon * RGBFrame.byteCount) }

            let initQ = driver.observe(session)[0]
            let initSample = try probe.sample(session.bodyPoses())[0]
            guard abs(Double(initSample[0]) * 1000.0 - (armEntity.position.x * 1000.0 + layout.cubeXMM)) < 0.05,
                abs(Double(initSample[1]) * 1000.0 - (armEntity.position.y * 1000.0 + layout.cubeYMM)) < 0.05,
                abs(Double(initSample[3]) * 1000.0 - (armEntity.position.x * 1000.0 + layout.binXMM)) < 0.05,
                abs(Double(initSample[4]) * 1000.0 - (armEntity.position.y * 1000.0 + layout.binYMM)) < 0.05
            else { throw ViewerError.load("Reset pose mismatch for " + layout.id) }

            states.append(initQ)
            samples.append(initSample)

            for t in 0..<horizon {
                try autoreleasepool {
                    var stepGrid = [Float]()
                    var stepWrist = [UInt8]()
                    var stepFixed = [UInt8]()

                    if needRender, let captureStage, let capture {
                        let poses = session.bodyPoses()
                        try captureStage.player.renderScene.update(poses: poses)
                        if captureWristGrid || captureWristFrame {
                            try wristView!.apply(captureStage, poses: poses)
                            let bgra = try capture.render()
                            guard bgra.bytesPerRow == 640 * 4 else {
                                throw ViewerError.load("Unexpected wrist row stride")
                            }
                            if captureWristGrid {
                                stepGrid = try gridSensor.observe(bgra: bgra.pixels, stride: bgra.bytesPerRow)
                                wristGridAll.append(stepGrid)
                            }
                            if captureWristFrame {
                                stepWrist = try wristFrameSensor.observe(bgra: bgra.pixels, stride: bgra.bytesPerRow)
                                wristFramesAll.append(contentsOf: stepWrist)
                            }
                        }
                        if captureFixedFrame {
                            applyFixedCamera(on: captureStage)
                            let bgra = try capture.render()
                            guard bgra.bytesPerRow == 640 * 4 else {
                                throw ViewerError.load("Unexpected fixed camera row stride")
                            }
                            stepFixed = try fixedFrameSensor.observe(bgra: bgra.pixels, stride: bgra.bytesPerRow)
                            fixedFramesAll.append(contentsOf: stepFixed)
                        }
                    }

                    let (rawExec, rawRec) = try stepPolicy(t, states[t], stepGrid, stepWrist, stepFixed)
                    let execCmd = try Self.clampAction(rawExec, bounds: jointBounds)
                    let recCmd = try Self.clampAction(rawRec, bounds: jointBounds)

                    driver.targets = [execCmd]
                    try session.step()

                    executedActions.append(execCmd)
                    actions.append(recCmd)
                    states.append(driver.observe(session)[0])
                    samples.append(try probe.sample(session.bodyPoses())[0])
                }
            }

            let score = try Objective.placement.score(samples.map { [$0] }, hold: hold)[0]
            return RolloutResult(
                states: states, actions: actions, executed: executedActions, samples: samples,
                score: score, wristGrid: wristGridAll, wristFrames: wristFramesAll, fixedFrames: fixedFramesAll)
        }

        func saveTrace(
            _ result: RolloutResult,
            to url: URL,
            includeCameras: Bool,
            metadata extra: [String: String]
        ) throws {
            var arrays: Weights = [
                "q": MLXArray(result.states).reshaped(horizon + 1, 1, 6),
                "action": MLXArray(result.actions).reshaped(horizon, 1, 6),
                "samples": MLXArray(result.samples).reshaped(horizon + 1, 1, 9),
                "reward": MLXArray([result.score.reward]),
                "success": MLXArray([Float(result.score.success ? 1 : 0)]),
            ]
            if includeCameras {
                arrays["executed_action"] = MLXArray(result.executed).reshaped(horizon, 1, 6)
                arrays["rgb"] = MLXArray(result.wristGrid)
                arrays["wrist"] = MLXArray(result.wristFrames, [horizon, RGBFrame.height, RGBFrame.width, 3])
                arrays["fixed"] = MLXArray(result.fixedFrames, [horizon, RGBFrame.height, RGBFrame.width, 3])
            }
            var info: [String: String] = [
                "task": exp.run.lastPathComponent,
                "scene": exp.project.scene,
                "joints": exp.project.names.joined(separator: ","),
                "fps": "30",
                "camera": wristID,
                "container": spec.plan.container,
            ]
            for (k, v) in extra { info[k] = v }
            try checkpoint(arrays, url, info)
        }

        // =========================================================================
        // PHASE 1: Automated Diverse + Recovery Demonstration Collection
        // =========================================================================
        print("Phase 1: collecting up to \(spec.plan.train.count) demonstrations (\(spec.plan.container))")
        fflush(stdout)

        var collectedIDs = [String]()
        var recoveryCollectedIDs = [String]()
        var failedIDs = [String]()
        var nominalAttempted = 0
        var nominalCollected = 0
        var recoveryAttempted = 0
        var recoveryCollected = 0

        for (idx, layout) in spec.plan.train.enumerated() {
            if layout.recovery { recoveryAttempted += 1 } else { nominalAttempted += 1 }
            let demoURL = demosDir.appendingPathComponent(layout.id + ".safetensors")
            if fm.fileExists(atPath: demoURL.path) {
                collectedIDs.append(layout.id)
                if layout.recovery {
                    recoveryCollected += 1
                    recoveryCollectedIDs.append(layout.id)
                } else {
                    nominalCollected += 1
                }
                continue
            }

            try autoreleasepool {
                let point = [layout.cubeXMM, layout.cubeYMM, layout.binXMM, layout.binYMM]

                @MainActor
                func collectAttempt(bias: [Float], perturbScale: Float) throws -> RolloutResult {
                    let keyframes = try planner.chain.keyframes(point, bias: bias, release: planner.height)
                    let expert = Transfer.interpolate(keyframes, times: planner.times, fps: 30)
                    guard expert.count == horizon else {
                        throw RuntimeError.invalid("unexpected expert horizon \(expert.count)")
                    }
                    return try runSimulation(
                        layout: layout,
                        captureWristGrid: true,
                        captureWristFrame: true,
                        captureFixedFrame: true
                    ) { t, _, _, _, _ in
                        let nominal = expert[t]
                        if layout.recovery && perturbScale > 0
                            && t >= layout.perturbStart && t < layout.perturbStart + layout.perturbDuration
                        {
                            let u = Double(t - layout.perturbStart) / Double(layout.perturbDuration)
                            let weight = Float(0.5 * (1.0 - Foundation.cos(2.0 * Double.pi * u))) * perturbScale
                            var perturbed = nominal
                            for j in 0..<6 { perturbed[j] += weight * layout.perturbRad[j] }
                            // Execute perturbed command to expose off-manifold observations, while recording
                            // the corrective expert command as supervision target (DAgger/DART recovery).
                            return (executed: perturbed, recorded: nominal)
                        }
                        return (executed: nominal, recorded: nominal)
                    }
                }

                var bestResult: RolloutResult?
                var usedBias: [Float] = [0, 0]
                var usedScale: Float = layout.recovery ? 1.0 : 0.0

                do {
                    var attempt = try collectAttempt(bias: usedBias, perturbScale: usedScale)
                    if !attempt.score.success && spec.plan.container == "bowl" {
                        // Measure physical landing miss in the hold tail and apply one bounded bias correction.
                        let tail = attempt.samples.suffix(hold)
                        let missX = tail.map { ($0[0] - $0[3]) * 1000 }.reduce(0, +) / Float(tail.count)
                        let missY = tail.map { ($0[1] - $0[4]) * 1000 }.reduce(0, +) / Float(tail.count)
                        let corrected: [Float] = [
                            Swift.min(8, Swift.max(-8, -missX)),
                            Swift.min(8, Swift.max(-8, -missY)),
                        ]
                        let retry = try collectAttempt(bias: corrected, perturbScale: usedScale)
                        if retry.score.success {
                            attempt = retry
                            usedBias = corrected
                        }
                    }
                    if !attempt.score.success && layout.recovery {
                        // Retry recovery once at half perturbation amplitude while preserving physical verification.
                        let retry = try collectAttempt(bias: usedBias, perturbScale: 0.5)
                        if retry.score.success {
                            attempt = retry
                            usedScale = 0.5
                        }
                    }
                    if attempt.score.success {
                        bestResult = attempt
                    }
                } catch {
                    print("Collect \(idx + 1)/\(spec.plan.train.count) \(layout.id) error: \(error)")
                    fflush(stdout)
                }

                if let ok = bestResult {
                    try saveTrace(
                        ok, to: demoURL, includeCameras: true,
                        metadata: [
                            "layout_id": layout.id,
                            "recovery": layout.recovery ? "true" : "false",
                            "perturb_scale": String(usedScale),
                            "release_bias_x_mm": String(usedBias[0]),
                            "release_bias_y_mm": String(usedBias[1]),
                        ])
                    collectedIDs.append(layout.id)
                    if layout.recovery {
                        recoveryCollected += 1
                        recoveryCollectedIDs.append(layout.id)
                    } else {
                        nominalCollected += 1
                    }
                    print(
                        "Collect \(idx + 1)/\(spec.plan.train.count) \(layout.id) OK reward=\(String(format: "%.3f", ok.score.reward))"
                    )
                } else {
                    failedIDs.append(layout.id)
                    print("Collect \(idx + 1)/\(spec.plan.train.count) \(layout.id) FAILED (filtered out)")
                }
                fflush(stdout)
            }
        }

        let summary = CollectionSummary(
            container: spec.plan.container,
            attempted: spec.plan.train.count,
            collected: collectedIDs.count,
            nominalAttempted: nominalAttempted,
            nominalCollected: nominalCollected,
            recoveryAttempted: recoveryAttempted,
            recoveryCollected: recoveryCollected,
            collectedIDs: collectedIDs,
            recoveryCollectedIDs: recoveryCollectedIDs,
            failedIDs: failedIDs)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(summary).write(
            to: base.appendingPathComponent("collection_summary.json"), options: .atomic)
        print(
            "Phase 1 complete: collected \(collectedIDs.count)/\(spec.plan.train.count) (recovery \(recoveryCollected)/\(recoveryAttempted))"
        )
        fflush(stdout)

        let minRequired = Swift.max(4, spec.plan.train.count / 2)
        guard collectedIDs.count >= minRequired else {
            throw RuntimeError.invalid(
                "insufficient verified demonstrations (\(collectedIDs.count)/\(spec.plan.train.count))")
        }

        // =========================================================================
        // PHASE 2: Controlled Multi-Model Training on Identical Verified Demos
        // =========================================================================
        print("Phase 2: training \(spec.models.count) models on \(collectedIDs.count) identical demos")
        fflush(stdout)

        let baseMeta: [String: String] = [
            "task": exp.run.lastPathComponent,
            "scene": exp.project.scene,
            "joints": exp.project.names.joined(separator: ","),
            "actions": "absolute radians",
            "width": "6",
            "fps": "30",
            "container": spec.plan.container,
            "train_demos": String(collectedIDs.count),
            "recovery_demos": String(recoveryCollected),
            "benchmark_seed": String(spec.plan.seed),
        ]

        func loadBaselineEpisodes() throws -> [Demonstration] {
            var episodes = [Demonstration]()
            episodes.reserveCapacity(collectedIDs.count)
            for id in collectedIDs {
                let (w, _) = try loadArraysAndMetadata(url: demosDir.appendingPathComponent(id + ".safetensors"))
                guard let q = w["q"], q.shape == [horizon + 1, 1, 6],
                    let a = w["action"], a.shape == [horizon, 1, 6],
                    let rgb = w["rgb"], rgb.shape == [horizon, 1728],
                    w["success"]?.asArray(Float.self) == [1]
                else { throw RuntimeError.invalid("corrupt demo " + id) }
                episodes.append(Demonstration(
                    states: Array(q.rows(width: 6).dropLast()),
                    actions: a.rows(width: 6),
                    goals: Batch(repeating: goalVec, count: horizon),
                    images: rgb.rows(width: 1728)))
            }
            return episodes
        }

        func loadVisualEpisodes(cameras: [String]) throws -> [VisualDemonstration] {
            var episodes = [VisualDemonstration]()
            episodes.reserveCapacity(collectedIDs.count)
            for id in collectedIDs {
                let (w, _) = try loadArraysAndMetadata(url: demosDir.appendingPathComponent(id + ".safetensors"))
                guard let q = w["q"], q.shape == [horizon + 1, 1, 6],
                    let a = w["action"], a.shape == [horizon, 1, 6],
                    w["success"]?.asArray(Float.self) == [1]
                else { throw RuntimeError.invalid("corrupt visual demo " + id) }
                var frames = [String: MLXArray]()
                for cam in cameras {
                    guard let arr = w[cam],
                        arr.shape == [horizon, RGBFrame.height, RGBFrame.width, 3],
                        arr.dtype == .uint8
                    else { throw RuntimeError.invalid("missing \(cam) frames in demo " + id) }
                    frames[cam] = arr
                }
                episodes.append(VisualDemonstration(
                    states: Array(q.rows(width: 6).dropLast()),
                    actions: a.rows(width: 6),
                    frames: frames))
            }
            return episodes
        }

        var trainingRecords = [ModelTrainingRecord]()

        for modelName in spec.models {
            let modelURL = modelsDir.appendingPathComponent(modelName + ".safetensors")
            let digestURL = modelsDir.appendingPathComponent(modelName + ".sha256")
            let started = ProcessInfo.processInfo.systemUptime

            let (finalLoss, arch, modelCameras) = try autoreleasepool { () -> (Float, String, [String]) in
                switch modelName {
                case "baseline_act_v1":
                    var meta = baseMeta
                    meta["camera"] = wristID
                    meta["input"] = "640x360 BGRA top-first, RGB 20x20 block means /255, HWC, normalized q"
                    let episodes = try loadBaselineEpisodes()
                    let loss = try ACTTrainer.train(
                        episodes, to: modelURL, metadata: meta,
                        chunkSize: spec.baselineChunkSize,
                        ensembleDecay: spec.ensembleDecay,
                        seed: spec.seed,
                        steps: spec.baselineSteps
                    ) { step in
                        if step.isMultiple(of: 100) || step == spec.baselineSteps {
                            print("  [\(modelName)] step \(step)/\(spec.baselineSteps)")
                            fflush(stdout)
                        }
                    }
                    return (loss, "ACT-v1", ["wrist"])

                case "joints_only", "wrist_cnn", "multicam_cnn":
                    let cams = modelName == "joints_only"
                        ? []
                        : (modelName == "wrist_cnn" ? ["wrist"] : ["wrist", "fixed"])
                    let episodes = try loadVisualEpisodes(cameras: cams)
                    let cfg = VisualACTTrainer.Config(
                        cameras: cams,
                        chunkSize: spec.chunkSize,
                        ensembleDecay: spec.ensembleDecay,
                        steps: spec.visualSteps,
                        batchSize: spec.batchSize,
                        seed: spec.seed)
                    let loss = try VisualACTTrainer.train(
                        episodes, to: modelURL, metadata: baseMeta, config: cfg
                    ) { step in
                        if step.isMultiple(of: 200) || step == spec.visualSteps {
                            print("  [\(modelName)] step \(step)/\(spec.visualSteps)")
                            fflush(stdout)
                        }
                    }
                    return (loss, "ACT-v2", cams)

                default:
                    throw RuntimeError.invalid("unknown benchmark model " + modelName)
                }
            }

            let elapsed = ProcessInfo.processInfo.systemUptime - started
            let hash = try Self.sha256Hex(of: modelURL)
            try (hash + "\n").write(to: digestURL, atomically: true, encoding: .utf8)
            trainingRecords.append(ModelTrainingRecord(
                model: modelName, architecture: arch, cameras: modelCameras,
                sha256: hash, finalMSE: finalLoss, seconds: elapsed,
                trainDemos: collectedIDs.count, recoveryDemos: recoveryCollected))
            print(
                "Trained \(modelName) (\(arch)) MSE=\(String(format: "%.6f", finalLoss)) time=\(String(format: "%.1fs", elapsed)) sha256=\(hash.prefix(12))"
            )
            fflush(stdout)
        }

        try encoder.encode(trainingRecords).write(
            to: modelsDir.appendingPathComponent("training_summary.json"), options: .atomic)

        // =========================================================================
        // PHASE 3: Frozen Strictly Held-Out & Shuffled-RGB Evaluation
        // =========================================================================
        print(
            "Phase 3: evaluating \(spec.evalConditions.count) conditions across \(spec.plan.heldOut.count) strictly held-out layouts"
        )
        fflush(stdout)

        // Build compact representative banks (up to ~1024 frames) for shuffled-RGB negative controls.
        let needV1Shuffle = spec.evalConditions.contains("baseline_act_v1_shuffled")
        let needV2Shuffle = spec.evalConditions.contains("wrist_cnn_shuffled")
            || spec.evalConditions.contains("multicam_cnn_shuffled")
        var v1ShuffleControl: ShuffledFrameControl?
        var v2ShuffleBanks = [String: [[UInt8]]]()

        if needV1Shuffle || needV2Shuffle {
            let totalFrames = collectedIDs.count * horizon
            let strideStep = Swift.max(1, totalFrames / 1024)
            var v1Bank = Batch()
            var wristBank = [[UInt8]]()
            var fixedBank = [[UInt8]]()
            for id in collectedIDs {
                try autoreleasepool {
                    let (w, _) = try loadArraysAndMetadata(url: demosDir.appendingPathComponent(id + ".safetensors"))
                    if needV1Shuffle, let rgb = w["rgb"] {
                        let rows = rgb.rows(width: 1728)
                        for t in Swift.stride(from: 0, to: rows.count, by: strideStep) {
                            v1Bank.append(rows[t])
                        }
                    }
                    if needV2Shuffle, let wr = w["wrist"], let fx = w["fixed"] {
                        let wrFlat = wr.asArray(UInt8.self)
                        let fxFlat = fx.asArray(UInt8.self)
                        let bpc = RGBFrame.byteCount
                        for t in Swift.stride(from: 0, to: horizon, by: strideStep) {
                            let off = t * bpc
                            wristBank.append(Array(wrFlat[off..<(off + bpc)]))
                            fixedBank.append(Array(fxFlat[off..<(off + bpc)]))
                        }
                    }
                }
            }
            if needV1Shuffle {
                v1ShuffleControl = try ShuffledFrameControl(frames: v1Bank, seed: spec.plan.seed)
            }
            if needV2Shuffle {
                v2ShuffleBanks["wrist"] = wristBank
                v2ShuffleBanks["fixed"] = fixedBank
            }
        }

        for condition in spec.evalConditions {
            let modelName: String
            let shuffled: Bool
            switch condition {
            case "baseline_act_v1": (modelName, shuffled) = ("baseline_act_v1", false)
            case "baseline_act_v1_shuffled": (modelName, shuffled) = ("baseline_act_v1", true)
            case "joints_only": (modelName, shuffled) = ("joints_only", false)
            case "wrist_cnn": (modelName, shuffled) = ("wrist_cnn", false)
            case "wrist_cnn_shuffled": (modelName, shuffled) = ("wrist_cnn", true)
            case "multicam_cnn": (modelName, shuffled) = ("multicam_cnn", false)
            case "multicam_cnn_shuffled": (modelName, shuffled) = ("multicam_cnn", true)
            default: throw RuntimeError.invalid("unknown eval condition " + condition)
            }

            let modelURL = modelsDir.appendingPathComponent(modelName + ".safetensors")
            let expectedHash = try String(
                contentsOf: modelsDir.appendingPathComponent(modelName + ".sha256"), encoding: .utf8
            ).trimmingCharacters(in: .whitespacesAndNewlines)
            func verifyFrozen() throws {
                let actual = try Self.sha256Hex(of: modelURL)
                guard actual == expectedHash else {
                    throw RuntimeError.invalid("frozen checkpoint changed: " + modelName)
                }
            }
            try verifyFrozen()

            let kind = modelName == "baseline_act_v1" ? "ACT" : "ACTv2"
            let policy = try LearnedPolicy(modelURL, kind: kind, joints: 6, horizon: horizon)
            let isV1 = modelName == "baseline_act_v1"
            let policyCameras = policy.cameras

            let multiShuffle: ShuffledMultiFrameControl?
            if shuffled && !isV1 {
                multiShuffle = try ShuffledMultiFrameControl(
                    banks: v2ShuffleBanks, cameras: policyCameras, seed: spec.plan.seed)
            } else {
                multiShuffle = nil
            }

            let condDir = evalDir.appendingPathComponent(condition)
            try fm.createDirectory(at: condDir, withIntermediateDirectories: true)

            var passedCount = 0
            for (trialIdx, layout) in spec.plan.heldOut.enumerated() {
                try autoreleasepool {
                    try verifyFrozen()
                    policy.reset()

                    let needGrid = isV1 && !shuffled
                    let needWrist = !isV1 && !shuffled && policyCameras.contains("wrist")
                    let needFixed = !isV1 && !shuffled && policyCameras.contains("fixed")

                    let saveInputs = trialIdx < spec.saveInputsCount
                    var savedGrid = Batch()
                    var savedWrist = [UInt8]()
                    var savedFixed = [UInt8]()
                    if saveInputs {
                        if isV1 { savedGrid.reserveCapacity(horizon) }
                        if !isV1 && policyCameras.contains("wrist") {
                            savedWrist.reserveCapacity(horizon * RGBFrame.byteCount)
                        }
                        if !isV1 && policyCameras.contains("fixed") {
                            savedFixed.reserveCapacity(horizon * RGBFrame.byteCount)
                        }
                    }

                    let result = try runSimulation(
                        layout: layout,
                        captureWristGrid: needGrid,
                        captureWristFrame: needWrist,
                        captureFixedFrame: needFixed
                    ) { t, q, grid, wrist, fixed in
                        let action: [Float]
                        if isV1 {
                            let img = shuffled ? v1ShuffleControl!.frame(at: t) : grid
                            if saveInputs { savedGrid.append(img) }
                            action = try policy.action(q, goal: goalVec, image: img)
                        } else {
                            var frameDict = [String: [UInt8]]()
                            if let multiShuffle {
                                frameDict = multiShuffle.frames(at: t)
                            } else {
                                if policyCameras.contains("wrist") { frameDict["wrist"] = wrist }
                                if policyCameras.contains("fixed") { frameDict["fixed"] = fixed }
                            }
                            if saveInputs {
                                if let wr = frameDict["wrist"] { savedWrist.append(contentsOf: wr) }
                                if let fx = frameDict["fixed"] { savedFixed.append(contentsOf: fx) }
                            }
                            action = try policy.action(q, goal: goalVec, frames: frameDict)
                        }
                        return (executed: action, recorded: action)
                    }

                    if result.score.success { passedCount += 1 }
                    let traceURL = condDir.appendingPathComponent(layout.id + ".safetensors")
                    try saveTrace(
                        result, to: traceURL, includeCameras: false,
                        metadata: [
                            "condition": condition,
                            "model": modelName,
                            "shuffled": shuffled ? "true" : "false",
                            "layout_id": layout.id,
                            "model_sha256": expectedHash,
                        ])

                    if saveInputs {
                        var inputArrays = Weights()
                        if isV1 {
                            inputArrays["rgb"] = MLXArray(savedGrid)
                        } else {
                            if policyCameras.contains("wrist") {
                                inputArrays["wrist"] = MLXArray(
                                    savedWrist, [horizon, RGBFrame.height, RGBFrame.width, 3])
                            }
                            if policyCameras.contains("fixed") {
                                inputArrays["fixed"] = MLXArray(
                                    savedFixed, [horizon, RGBFrame.height, RGBFrame.width, 3])
                            }
                        }
                        if !inputArrays.isEmpty {
                            try checkpoint(
                                inputArrays,
                                condDir.appendingPathComponent(layout.id + ".inputs.safetensors"),
                                ["condition": condition, "layout_id": layout.id])
                        }
                    }

                    print(
                        "Eval [\(condition)] \(trialIdx + 1)/\(spec.plan.heldOut.count) \(layout.id) success=\(result.score.success ? 1 : 0) reward=\(String(format: "%.3f", result.score.reward))"
                    )
                    fflush(stdout)
                }
            }

            try verifyFrozen()
            print("Condition \(condition): \(passedCount)/\(spec.plan.heldOut.count) placed (sha256 verified)")
            fflush(stdout)
        }

        print("Visual benchmark complete")
        fflush(stdout)
    }
}
