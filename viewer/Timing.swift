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

    static func report() {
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
