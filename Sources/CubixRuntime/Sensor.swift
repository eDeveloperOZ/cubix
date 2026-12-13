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
