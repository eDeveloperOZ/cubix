import Foundation

/// One physical placement layout (cube XY and container XY in mm relative to robot base),
/// plus optional recovery perturbation schedule for DAgger-style recovery demonstrations.
public struct PlacementLayout: Codable, Equatable {
    public let id: String
    public let cubeXMM: Double
    public let cubeYMM: Double
    public let binXMM: Double
    public let binYMM: Double
    public let recovery: Bool
    public let perturbStart: Int
    public let perturbDuration: Int
    public let perturbRad: [Float]

    public init(
        id: String,
        cubeXMM: Double,
        cubeYMM: Double,
        binXMM: Double,
        binYMM: Double,
        recovery: Bool = false,
        perturbStart: Int = 0,
        perturbDuration: Int = 0,
        perturbRad: [Float] = []
    ) {
        self.id = id
        self.cubeXMM = cubeXMM
        self.cubeYMM = cubeYMM
        self.binXMM = binXMM
        self.binYMM = binYMM
        self.recovery = recovery
        self.perturbStart = perturbStart
        self.perturbDuration = perturbDuration
        self.perturbRad = perturbRad
    }

    public func distanceMM(to other: PlacementLayout) -> Double {
        let dx = cubeXMM - other.cubeXMM
        let dy = cubeYMM - other.cubeYMM
        let du = binXMM - other.binXMM
        let dv = binYMM - other.binYMM
        return (dx * dx + dy * dy + du * du + dv * dv).squareRoot()
    }
}

/// Strictly disjoint train, recovery, and held-out placement layout generator.
/// Uses `ResetStream` so Swift and Python produce identical plans for a given seed.
public struct PlacementBenchmarkPlan: Codable, Equatable {
    public let version: Int
    public let seed: UInt32
    public let container: String
    public let minSeparationMM: Double
    public let train: [PlacementLayout]
    public let heldOut: [PlacementLayout]

    public init(
        version: Int = 1,
        seed: UInt32,
        container: String,
        minSeparationMM: Double,
        train: [PlacementLayout],
        heldOut: [PlacementLayout]
    ) throws {
        self.version = version
        self.seed = seed
        self.container = container
        self.minSeparationMM = minSeparationMM
        self.train = train
        self.heldOut = heldOut
        try validate()
    }

    public func validate() throws {
        guard version == 1, !train.isEmpty, !heldOut.isEmpty,
            ["tray", "bowl"].contains(container), minSeparationMM.isFinite, minSeparationMM > 0
        else { throw RuntimeError.invalid("placement benchmark plan") }
        guard Set(train.map(\.id)).count == train.count,
            Set(heldOut.map(\.id)).count == heldOut.count,
            Set(train.map(\.id)).isDisjoint(with: Set(heldOut.map(\.id)))
        else { throw RuntimeError.invalid("duplicate layout IDs") }
        for t in train {
            if t.recovery {
                guard t.perturbStart >= 5, t.perturbDuration >= 4, t.perturbRad.count == 6,
                    t.perturbRad.allSatisfy(\.isFinite)
                else { throw RuntimeError.invalid("invalid recovery schedule") }
            }
            for h in heldOut {
                guard t.distanceMM(to: h) >= minSeparationMM - 1e-9 else {
                    throw RuntimeError.invalid("train layout overlaps held-out split")
                }
            }
        }
    }

    /// Generate a deterministic, strictly disjoint train (nominal + recovery) and held-out plan.
    public static func generate(
        trainCount: Int,
        recoveryCount: Int,
        heldOutCount: Int,
        seed: UInt32 = 42,
        container: String = "tray",
        centerCubeMM: (Double, Double) = (215, -46),
        centerBinMM: (Double, Double) = (215, 75),
        cubeHalfRangeMM: (Double, Double) = (10, 10),
        binHalfRangeMM: (Double, Double) = (0, 0),
        minSeparationMM: Double = 2.0
    ) throws -> PlacementBenchmarkPlan {
        guard trainCount >= 1, recoveryCount >= 0, recoveryCount <= trainCount, heldOutCount >= 1,
            cubeHalfRangeMM.0 >= 0, cubeHalfRangeMM.1 >= 0, binHalfRangeMM.0 >= 0, binHalfRangeMM.1 >= 0,
            minSeparationMM > 0
        else { throw RuntimeError.invalid("benchmark generation arguments") }

        var rng = ResetStream(seed: seed, round: 0)
        func roundHalf(_ v: Double) -> Double { (v * 2.0).rounded() / 2.0 }
        func sampleCoords() -> (Double, Double, Double, Double) {
            let cx = roundHalf(centerCubeMM.0 + (rng.uniform() * 2 - 1) * cubeHalfRangeMM.0)
            let cy = roundHalf(centerCubeMM.1 + (rng.uniform() * 2 - 1) * cubeHalfRangeMM.1)
            let bx = roundHalf(centerBinMM.0 + (rng.uniform() * 2 - 1) * binHalfRangeMM.0)
            let by = roundHalf(centerBinMM.1 + (rng.uniform() * 2 - 1) * binHalfRangeMM.1)
            return (cx, cy, bx, by)
        }

        // Sample held-out test set first so it is frozen before training sampling.
        var heldOut = [PlacementLayout]()
        var attempts = 0
        while heldOut.count < heldOutCount {
            attempts += 1
            guard attempts < heldOutCount * 400 + 2000 else {
                throw RuntimeError.invalid("unable to sample disjoint held-out layouts")
            }
            let (cx, cy, bx, by) = sampleCoords()
            let candidate = PlacementLayout(
                id: String(format: "heldout_%03d", heldOut.count),
                cubeXMM: cx, cubeYMM: cy, binXMM: bx, binYMM: by)
            if heldOut.allSatisfy({ $0.distanceMM(to: candidate) >= minSeparationMM }) {
                heldOut.append(candidate)
            }
        }

        // Sample training set strictly separated from every held-out layout.
        let nominalCount = trainCount - recoveryCount
        var train = [PlacementLayout]()
        attempts = 0
        while train.count < trainCount {
            attempts += 1
            guard attempts < trainCount * 400 + 4000 else {
                throw RuntimeError.invalid("unable to sample disjoint training layouts")
            }
            let (cx, cy, bx, by) = sampleCoords()
            let isRecovery = train.count >= nominalCount
            let start = isRecovery ? 12 + Int(rng.uniform() * 34.0) : 0
            let duration = isRecovery ? 10 + Int(rng.uniform() * 10.0) : 0
            var perturb = [Float]()
            if isRecovery {
                // Perturb the 5 arm joints mildly (keep gripper jaw untouched at index 5).
                let amps: [Double] = [0.055, 0.045, 0.045, 0.045, 0.04, 0.0]
                perturb = amps.map { amp in
                    if amp == 0 { return 0 }
                    return Float((rng.uniform() * 2 - 1) * amp)
                }
            }
            let prefix = isRecovery ? "recovery" : "train"
            let candidate = PlacementLayout(
                id: String(format: "%@_%03d", prefix, train.count),
                cubeXMM: cx, cubeYMM: cy, binXMM: bx, binYMM: by,
                recovery: isRecovery,
                perturbStart: start,
                perturbDuration: duration,
                perturbRad: perturb)
            if heldOut.allSatisfy({ $0.distanceMM(to: candidate) >= minSeparationMM }) {
                train.append(candidate)
            }
        }

        return try PlacementBenchmarkPlan(
            seed: seed, container: container, minSeparationMM: minSeparationMM,
            train: train, heldOut: heldOut)
    }
}
