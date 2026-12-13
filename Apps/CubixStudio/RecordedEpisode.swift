import Foundation
import MLX

/// Recordings are indexed across the project, including tasks without trained models.
struct RecordedEpisode: Identifiable {
    let id: URL  // extension-free base shared by the native and optional legacy export
    let version: Int
    let instruction: String
    let recorded: Date
    let movie: URL?
    let scene: URL
    let native: Bool
    var run: URL { id.deletingLastPathComponent() }
    var shortID: String { String(id.lastPathComponent.dropFirst(5).prefix(6)) }

    static func list(_ root: URL, versions: [UUID]) throws -> [Self] {
        struct Document: Decodable {
            struct TaskText: Decodable { let instruction: String }
            let task: TaskText
        }
        let fm = FileManager.default
        var rows = [Self]()
        for (i, version) in versions.enumerated() {
            let scene = WorkspaceIndex.scene(version, in: root)
            let experiments = scene.appendingPathComponent("experiments")
            for run in try ModelRecord.list(experiments) {
                guard run.lastPathComponent.count == 64, run.lastPathComponent.allSatisfy(\.isHexDigit) else {
                    continue
                }
                let bases = Set(
                    try ModelRecord.list(run).filter {
                        $0.lastPathComponent.hasPrefix("demo-") && ["safetensors", "npz"].contains($0.pathExtension)
                    }.map { $0.deletingPathExtension() })
                guard !bases.isEmpty else { continue }
                let doc = try? JSONDecoder().decode(
                    Document.self, from: Data(contentsOf: run.appendingPathComponent("task.json")))
                for base in bases {
                    let native = fm.fileExists(atPath: base.appendingPathExtension("safetensors").path)
                    let file = base.appendingPathExtension(native ? "safetensors" : "npz")
                    let date = try file.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate
                    let adjacent = base.appendingPathExtension("mp4")
                    let dataset = run.appendingPathComponent("datasets").appendingPathComponent(
                        String(base.lastPathComponent.dropFirst(5)))
                    let exported = try ModelRecord.list(dataset.appendingPathComponent("videos")).map {
                        $0.appendingPathComponent("chunk-000/file-000.mp4")
                    }
                    let movie = ([adjacent] + exported).first(where: { fm.isReadableFile(atPath: $0.path) })
                    rows.append(
                        Self(
                            id: base, version: i + 1, instruction: doc?.task.instruction ?? "Unknown task",
                            recorded: date ?? .distantPast, movie: movie, scene: scene, native: native))
                }
            }
        }
        return rows.sorted { $0.recorded > $1.recorded }
    }

    struct Details: Decodable {
        let frames: Int?
        let fps: Int?
        let manual: Bool?
        let passed: Bool?
        let camera: String?
        var length: String {
            guard let frames else { return "Unknown length" }
            guard let fps, fps > 0 else { return "\(frames) frames" }
            return String(format: "%d frames · %.2f s", frames, Double(frames) / Double(fps))
        }
    }

    func details() throws -> Details {
        if !native {
            guard let adapter = Adapter() else { throw RuntimeError.invalid("Legacy metadata needs the adapter") }
            let data = try adapter.call(["episode", id.appendingPathExtension("npz").path])
            return try JSONDecoder().decode(Details.self, from: data)
        }
        let (arrays, info) = try loadArraysAndMetadata(url: id.appendingPathExtension("safetensors"))
        guard info["task"] == nil || info["task"] == run.lastPathComponent else {
            throw RuntimeError.invalid("Recording task mismatch")
        }
        let success = arrays["success"]
        let result = success?.size == 1 ? success?.asArray(Float.self).first : nil
        return Details(
            frames: arrays["action"]?.shape.first, fps: info["fps"].flatMap(Int.init),
            manual: info["manual"].flatMap(Bool.init), passed: result == 1 ? true : result == 0 ? false : nil,
            camera: arrays["rgb"] == nil ? nil : info["camera"] ?? "Unknown camera")
    }

    func sensor(_ camera: String?) -> String {
        guard let camera else { return "Joints only" }
        if camera == "scene" { return "Default scene" }
        if camera.hasPrefix("wrist_") { return "Wrist · " + camera.suffix(6) }
        let file = scene.appendingPathComponent("cameras/views.json")
        let cameras = try? JSONDecoder().decode([SavedCamera].self, from: Data(contentsOf: file))
        return cameras?.first(where: { $0.id == camera })?.name ?? camera
    }
}
