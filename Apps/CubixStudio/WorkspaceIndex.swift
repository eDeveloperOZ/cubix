import Foundation
import SteelViewer

// Keep the workspace envelope outside the v1 scene identity and task directories.
struct WorkspaceIndex: Codable {
    var format = 1
    var versions: [UUID] = []
    var active: UUID?
    var blankGoal: Goal?
    var orbit: SavedCamera?
    var camera: String?
    var selection: UUID?

    static func manifest(_ root: URL) -> URL { root.appendingPathComponent("Workspace.json") }
    static func scene(_ id: UUID, in root: URL) -> URL { root.appendingPathComponent("Scenes/" + id.uuidString) }

    static func read(_ root: URL) throws -> Self {
        let index = try JSONDecoder().decode(Self.self, from: Data(contentsOf: manifest(root)))
        guard index.format == 1, Set(index.versions).count == index.versions.count,
            index.active.map(index.versions.contains) ?? true
        else { throw ViewerError.load("Invalid workspace version") }
        return index
    }

    func write(to root: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .prettyPrinted]
        try encoder.encode(self).write(to: Self.manifest(root), options: .atomic)
    }

    // Never follow a selected snapshot's symlinks to an external project or weights.
    static func verifyTree(_ root: URL) throws {
        var failure: Error?
        let fm = FileManager.default
        guard
            let entries = fm.enumerator(
                at: root, includingPropertiesForKeys: [.isSymbolicLinkKey],
                errorHandler: { _, error in
                    failure = error
                    return false
                })
        else { throw ViewerError.load("Cannot read project") }
        for case let url as URL in entries {
            if try url.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink == true {
                throw ViewerError.load("Copy linked files into the project before opening it.")
            }
        }
        if let failure { throw failure }
    }

    static func requireSeparate(_ destination: URL, from source: URL) throws {
        let target = destination.standardizedFileURL.resolvingSymlinksInPath().path
        let parent = source.standardizedFileURL.resolvingSymlinksInPath().path
        guard target != parent, !target.hasPrefix(parent + "/") else {
            throw ViewerError.load("Choose a folder outside the source project.")
        }
    }

    static func create(_ destination: URL, copying source: URL? = nil) throws {
        let fm = FileManager.default
        let url = destination.standardizedFileURL.resolvingSymlinksInPath()
        guard !fm.fileExists(atPath: url.path) else { throw ViewerError.load("Choose a new folder name.") }
        try fm.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        if let source {
            try requireSeparate(url, from: source)
            try verifyTree(source)
            try fm.copyItem(at: source, to: url)
        } else {
            try fm.createDirectory(at: url, withIntermediateDirectories: false)
        }
    }

    static func wrap(_ source: URL, in root: URL) throws -> Self {
        try requireSeparate(root, from: source)
        try verifyTree(source)
        try create(root)
        let id = UUID()
        try create(scene(id, in: root), copying: source)
        let result = Self(versions: [id], active: id)
        try result.write(to: root)
        return result
    }

    func records(in root: URL) throws -> [ModelRecord] {
        var result = [ModelRecord]()
        for (i, version) in versions.enumerated().reversed() {
            let scene = Self.scene(version, in: root)
            let folder = scene.appendingPathComponent("experiments")
            for run in try ModelRecord.list(folder).sorted(by: { $0.path < $1.path }) {
                guard run.lastPathComponent.count == 64, run.lastPathComponent.allSatisfy(\.isHexDigit) else {
                    continue
                }
                let doc = try JSONDecoder().decode(
                    TaskRecord.self, from: Data(contentsOf: run.appendingPathComponent("task.json")))
                let files = try ModelRecord.list(run)
                let demos = Set(
                    files.filter {
                        $0.lastPathComponent.hasPrefix("demo-") && ["npz", "safetensors"].contains($0.pathExtension)
                    }.map { $0.deletingPathExtension() }
                ).count
                let history = try ModelRecord.list(run.appendingPathComponent("history")).sorted { $0.path < $1.path }
                for file in files.sorted(by: { $0.path < $1.path }) + history where file.pathExtension == "safetensors"
                {
                    let name = file.deletingPathExtension().lastPathComponent
                    let method = history.contains(file) ? String(name.split(separator: "-").last ?? "") : name
                    guard ["Imitation", "RL", "PPO", "RGB", "ACT", "Trajectory", "Placement"].contains(method) else {
                        continue
                    }
                    result.append(
                        ModelRecord(
                            scene: scene, number: i + 1, run: run, weight: file, method: method,
                            instruction: doc.task.instruction, demos: demos))
                }
            }
        }
        return result
    }
}

private struct TaskRecord: Decodable { let task: Goal }

struct ModelRecord: Identifiable {
    let scene: URL
    let number: Int
    let run, weight: URL
    let method, instruction: String
    let demos: Int
    var id: URL { weight }
    var subtitle: String {
        let archived =
            weight.deletingLastPathComponent().path == run.path ? "" : " · " + weight.lastPathComponent.prefix(6)
        return
            "Scene v\(number) · \(run.lastPathComponent.prefix(7))\(archived) · \(demos) \(demos == 1 ? "demo" : "demos")"
    }

    static func list(_ url: URL) throws -> [URL] {
        guard FileManager.default.fileExists(atPath: url.path) else { return [] }
        return try FileManager.default.contentsOfDirectory(at: url, includingPropertiesForKeys: nil)
    }

    // All configuration writes and playback artifacts go to a disposable copy.
    func stage(in scratch: URL) throws -> URL {
        let fm = FileManager.default
        let copy = scratch.appendingPathComponent(UUID().uuidString)
        try WorkspaceIndex.verifyTree(scene)
        try WorkspaceIndex.create(copy)
        for item in try Self.list(scene) where !["cubix-task.json", "experiments"].contains(item.lastPathComponent) {
            try fm.copyItem(at: item, to: copy.appendingPathComponent(item.lastPathComponent))
        }
        let target = copy.appendingPathComponent("experiments/" + run.lastPathComponent)
        try WorkspaceIndex.create(target, copying: run)
        try fm.copyItem(at: run.appendingPathComponent("task.json"), to: copy.appendingPathComponent("cubix-task.json"))
        let active = target.appendingPathComponent(method + ".safetensors")
        if weight.deletingLastPathComponent().path != run.path {
            if fm.fileExists(atPath: active.path) { try fm.removeItem(at: active) }
            try fm.copyItem(at: weight, to: active)
        }
        return copy
    }
}
