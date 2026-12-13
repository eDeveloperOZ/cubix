import Foundation
import SteelViewer

// Isolated optional dataset conversions. No interpreter
// in Studio. A failed child cannot bring down the editor or consume a later reply.
struct Adapter {
    let executable: URL
    init?() {
        let env = ProcessInfo.processInfo.environment
        guard env["CUBIX_NO_PYTHON"] != "1" else { return nil }
        let root = Bundle.main.bundleURL.deletingLastPathComponent().deletingLastPathComponent()
        let local = FileManager.default.fileExists(atPath: root.appendingPathComponent("cubix/adapter.py").path)
        guard
            let path = env["CUBIX_PYTHON"] ?? (local ? root.appendingPathComponent(".venv/bin/python").path : nil),
            path.hasPrefix("/"),
            FileManager.default.isExecutableFile(atPath: path)
        else { return nil }
        executable = URL(fileURLWithPath: path)
    }

    func call(_ arguments: [String], payload: Data = Data()) throws -> Data {
        let process = Process()
        process.executableURL = executable
        process.arguments = ["-I", "-m", "cubix.adapter"] + arguments
        let out = Pipe()
        let input = Pipe()
        process.standardInput = input
        process.standardOutput = out
        try Task.checkCancellation()
        try process.run()
        let timeout = DispatchWorkItem { if process.isRunning { process.terminate() } }
        DispatchQueue.global().asyncAfter(deadline: .now() + 120, execute: timeout)
        defer {
            timeout.cancel()
            if process.isRunning { process.terminate() }
        }
        try input.fileHandleForWriting.write(contentsOf: payload)
        try input.fileHandleForWriting.close()
        let reply = try out.fileHandleForReading.readToEnd() ?? Data()
        process.waitUntilExit()
        guard process.terminationStatus == 0 else {
            throw ViewerError.load(
                String(data: reply, encoding: .utf8).flatMap { $0.isEmpty ? nil : $0 }
                    ?? "Compatibility adapter failed")
        }
        return reply
    }
}
