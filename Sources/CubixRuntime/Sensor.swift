public protocol ImageSensor {
    mutating func observe(bgra: [UInt8], stride: Int) throws -> [Float]
}

/// Top row first, interleaved HWC. Match Python's two Float32 divisions.
public struct RGBGrid: ImageSensor {
    private var features = [Float](repeating: 0, count: 18 * 32 * 3)
    public init() {}

    public mutating func observe(bgra: [UInt8], stride: Int) throws -> [Float] {
        guard stride >= 2560, bgra.count / stride == 360 else { throw RuntimeError.invalid("640x360 BGRA") }
        for row in 0..<18 {
            for column in 0..<32 {
                var r = 0
                var g = 0
                var b = 0
                for y in 0..<20 {
                    var offset = (row * 20 + y) * stride + column * 80
                    for _ in 0..<20 {
                        b += Int(bgra[offset])
                        g += Int(bgra[offset + 1])
                        r += Int(bgra[offset + 2])
                        offset += 4
                    }
                }
                let index = (row * 32 + column) * 3
                features[index] = Float(r) / 400 / 255
                features[index + 1] = Float(g) / 400 / 255
                features[index + 2] = Float(b) / 400 / 255
            }
        }
        return features
    }
}

/// The complete policy input. Packed RGB8 and pooled HWC features have
/// the same origin (top left) and refer to the same pre-action joint sample.
public struct CameraObservation {
    public let joints: [Float]
    public let rgb: [UInt8]
    public let features: [Float]

    public init<S: ImageSensor>(joints: [Float], bgra: [UInt8], stride: Int, sensor: inout S) throws {
        guard !joints.isEmpty, joints.allSatisfy(\.isFinite), stride >= 640 * 4,
              bgra.count / stride == 360, bgra.count % stride == 0 else { throw RuntimeError.invalid("camera frame") }
        self.joints = joints
        features = try sensor.observe(bgra: bgra, stride: stride)
        var bytes = [UInt8](repeating: 0, count: 640 * 360 * 3)
        var output = 0
        for y in 0..<360 {
            var input = y * stride
            for _ in 0..<640 {
                bytes[output] = bgra[input + 2]
                bytes[output + 1] = bgra[input + 1]
                bytes[output + 2] = bgra[input]
                input += 4
                output += 3
            }
        }
        rgb = bytes
    }
}

/// Typed observation channel identifier used to bind sensors, tasks and models.
public enum SensorKind: String, Codable, Equatable {
    case rgbGrid = "rgb_grid"
    case depthGrid = "depth_grid"
    case joints = "joints"
    case jointVelocities = "joint_velocities"
    case objectPoses = "object_poses"
    case contacts = "contacts"
}

/// Versioned observation channel contract for multi-sensor policies.
public struct SensorChannel: Codable, Equatable {
    public let id: String
    public let kind: SensorKind
    public let width: Int
    public let version: Int

    public init(id: String, kind: SensorKind, width: Int, version: Int = 1) throws {
        guard !id.isEmpty, width > 0, version >= 1 else {
            throw RuntimeError.invalid("sensor channel")
        }
        self.id = id
        self.kind = kind
        self.width = width
        self.version = version
    }
}

/// Ordered schema assembling and slicing heterogeneous pre-step sensor channels.
public struct ObservationSchema: Codable, Equatable {
    public let version: Int
    public let channels: [SensorChannel]
    public var totalWidth: Int { channels.reduce(0) { $0 + $1.width } }

    public init(channels: [SensorChannel], version: Int = 1) throws {
        guard version >= 1, !channels.isEmpty,
            Set(channels.map(\.id)).count == channels.count
        else { throw RuntimeError.invalid("observation schema") }
        self.version = version
        self.channels = channels
    }

    public func assemble(_ values: [String: [Float]]) throws -> [Float] {
        var result = [Float]()
        result.reserveCapacity(totalWidth)
        for channel in channels {
            guard let slice = values[channel.id], slice.count == channel.width,
                slice.allSatisfy(\.isFinite)
            else { throw RuntimeError.invalid("missing or invalid channel " + channel.id) }
            result += slice
        }
        return result
    }

    public func slice(_ flat: [Float], channel id: String) throws -> [Float] {
        guard flat.count == totalWidth, flat.allSatisfy(\.isFinite) else {
            throw RuntimeError.invalid("observation vector size")
        }
        var offset = 0
        for channel in channels {
            if channel.id == id { return Array(flat[offset..<(offset + channel.width)]) }
            offset += channel.width
        }
        throw RuntimeError.invalid("unknown channel " + id)
    }
}

/// Deterministic 20x20 mean-pooled depth sensor (640x360 Float32 meters -> 18x32 normalized [0, 1]).
public struct DepthGrid {
    public let minMeters: Float
    public let maxMeters: Float
    private var features = [Float](repeating: 0, count: 18 * 32)

    public init(minMeters: Float = 0.05, maxMeters: Float = 2.0) throws {
        guard minMeters.isFinite, maxMeters.isFinite, minMeters >= 0, maxMeters > minMeters else {
            throw RuntimeError.invalid("depth range")
        }
        self.minMeters = minMeters
        self.maxMeters = maxMeters
    }

    public mutating func observe(depth: [Float], stride: Int = 640) throws -> [Float] {
        guard stride >= 640, depth.count / stride == 360, depth.count % stride == 0 else {
            throw RuntimeError.invalid("640x360 depth frame")
        }
        let span = maxMeters - minMeters
        for row in 0..<18 {
            for column in 0..<32 {
                var sum: Float = 0
                for y in 0..<20 {
                    let base = (row * 20 + y) * stride + column * 20
                    for x in 0..<20 {
                        let raw = depth[base + x]
                        let clamped: Float
                        if raw.isFinite && raw > 0 {
                            clamped = min(maxMeters, max(minMeters, raw))
                        } else {
                            clamped = maxMeters
                        }
                        sum += clamped
                    }
                }
                features[row * 32 + column] = (sum / 400 - minMeters) / span
            }
        }
        return features
    }
}

/// Synchronized pre-action observation carrying multiple named camera feature streams.
public struct MultiCameraObservation: Equatable {
    public let joints: [Float]
    public let cameras: [String: [Float]]
    public let simulationTime: Double

    public init(joints: [Float], cameras: [String: [Float]], simulationTime: Double = 0) throws {
        guard !joints.isEmpty, joints.allSatisfy(\.isFinite), !cameras.isEmpty,
            simulationTime.isFinite, simulationTime >= 0,
            cameras.allSatisfy({ !$0.key.isEmpty && !$0.value.isEmpty && $0.value.allSatisfy(\.isFinite) })
        else { throw RuntimeError.invalid("multi-camera observation") }
        self.joints = joints
        self.cameras = cameras
        self.simulationTime = simulationTime
    }
}

/// Exact 8x8 box-averaged RGB8 frame (640x360 BGRA8 top-first -> 45x80x3 UInt8 HWC).
/// Uses integer floor division (`sum >> 6`) for bit-for-bit Swift/Python parity
/// and 4x smaller RAM/disk footprint on unified-memory Apple silicon hosts.
public struct RGBFrame {
    public static let height = 45
    public static let width = 80
    public static let byteCount = height * width * 3
    private var bytes = [UInt8](repeating: 0, count: byteCount)

    public init() {}

    public mutating func observe(bgra: [UInt8], stride: Int) throws -> [UInt8] {
        guard stride >= 2560, bgra.count / stride == 360, bgra.count % stride == 0 else {
            throw RuntimeError.invalid("640x360 BGRA")
        }
        for row in 0..<Self.height {
            for col in 0..<Self.width {
                var r = 0
                var g = 0
                var b = 0
                for y in 0..<8 {
                    var offset = (row * 8 + y) * stride + col * 32
                    for _ in 0..<8 {
                        b += Int(bgra[offset])
                        g += Int(bgra[offset + 1])
                        r += Int(bgra[offset + 2])
                        offset += 4
                    }
                }
                let idx = (row * Self.width + col) * 3
                bytes[idx] = UInt8(r >> 6)
                bytes[idx + 1] = UInt8(g >> 6)
                bytes[idx + 2] = UInt8(b >> 6)
            }
        }
        return bytes
    }
}

