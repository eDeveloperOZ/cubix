/// PCG XSL RR 128/64 with a four-word SeedSequence pool, matching the
/// two UInt32 entropy words used by numpy.default_rng([seed, round]).
/// Keep the two limbs explicit for deployment on macOS 14.
public struct ResetStream {
    private var high: UInt64 = 0, low: UInt64 = 0
    private let incHigh: UInt64, incLow: UInt64

    public init(seed: UInt32, round: UInt32 = 0) {
        var salt: UInt32 = 0x43b0_d7e5
        func mix(_ value: UInt32, _ multiplier: UInt32) -> UInt32 {
            let v = value ^ salt
            salt = salt &* multiplier
            let product = v &* salt
            return product ^ (product >> 16)
        }
        var pool = [seed, round, 0, 0].map { mix($0, 0x931e_8875) }
        for i in 0..<4 {
            for j in 0..<4 where i != j {
                let v = 0xca01_f9dd &* pool[j] &- 0x4973_f715 &* mix(pool[i], 0x931e_8875)
                pool[j] = v ^ (v >> 16)
            }
        }
        salt = 0x8b51_f9dd
        let words = (0..<8).map { UInt64(mix(pool[$0 % 4], 0x58f3_8ded)) }
        let seedHigh = words[0] | words[1] << 32
        let seedLow = words[2] | words[3] << 32
        let streamHigh = words[4] | words[5] << 32
        let streamLow = words[6] | words[7] << 32
        incHigh = streamHigh << 1 | streamLow >> 63
        incLow = streamLow << 1 | 1
        low = incLow &+ seedLow
        high = incHigh &+ seedHigh &+ (low < seedLow ? 1 : 0)
        advance()
    }

    private mutating func advance() {
        let m: UInt64 = 0x4385_df64_9fcc_f645
        let product = low.multipliedFullWidth(by: m)
        high = product.high &+ (high &* m) &+ (low &* 0x2360_ed05_1fc6_5da4) &+ incHigh
        low = product.low &+ incLow
        if low < incLow { high &+= 1 }
    }

    public mutating func uniform() -> Double {
        advance()
        let bits = high ^ low
        let r = Int(high >> 58)
        return Double((bits >> r | bits << (64 - r)) >> 11) * 0x1p-53
    }
}
