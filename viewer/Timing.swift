import Foundation

// Opt in for serial Studio integration checks only.
@MainActor
enum Timing {
    static let enabled = ProcessInfo.processInfo.environment["CUBIX_BENCH"] == "1"
    static var samples = [String: [Double]]()
    static var now: Double { enabled ? ProcessInfo.processInfo.systemUptime : 0 }

    static func record(_ name: @autoclosure () -> String, since start: Double) {
        if enabled { samples[name(), default: []].append((now - start) * 1000) }
    }

    private static var previous: UInt?
    private static var reuses = 0, comparisons = 0
    static func observeStorage(_ features: [Float]) {
        let address = features.withUnsafeBufferPointer { UInt(bitPattern: $0.baseAddress) }
        if let previous {
            comparisons += 1
            if previous == address { reuses += 1 }
        }
        previous = address
    }

    static func report() {
        if comparisons > 0 {
            print("Consecutive feature storage reuses", reuses, "/", comparisons)
            previous = nil
            comparisons = 0
            reuses = 0
        }
        for key in samples.keys.sorted() {
            let row = samples[key]!
            let warm = row.count > 10 ? 5 : 0
            let values = row.dropFirst(warm).sorted()
            func percentile(_ p: Double) -> Double { values[Int(ceil(Double(values.count) * p)) - 1] }
            print(
                "ms", key, values.count, percentile(0.5), percentile(0.95),
                values.reduce(0, +) / Double(values.count))
        }
        samples.removeAll()
    }
}
