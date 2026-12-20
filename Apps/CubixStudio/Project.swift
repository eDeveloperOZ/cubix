import CryptoKit
import Foundation
import SteelViewer

// v1 uses Python json.dumps(sort_keys=True) for scene and task identity.
private func canonical(_ value: Any) throws -> String {
    if let dict = value as? [String: Any] {
        return "{"
            + (try dict.keys.sorted().map { try canonical($0) + ": " + canonical(dict[$0]!) }).joined(
                separator: ", ") + "}"
    }
    if let items = value as? [Any] {
        return "[" + (try items.map(canonical)).joined(separator: ", ") + "]"
    }
    if let s = value as? String {
        var text = "\""
        for code in s.utf16 {
            switch code {
            case 34, 92: text += "\\" + String(UnicodeScalar(code)!)
            case 8: text += "\\b"
            case 9: text += "\\t"
            case 10: text += "\\n"
            case 12: text += "\\f"
            case 13: text += "\\r"
            case 32...126: text += String(UnicodeScalar(code)!)
            default: text += String(format: "\\u%04x", code)
            }
        }
        return text + "\""
    }
    guard let number = value as? NSNumber else { throw RuntimeError.invalid("task value") }
    if CFGetTypeID(number) == CFBooleanGetTypeID() { return number.boolValue ? "true" : "false" }
    return ["d", "f"].contains(String(cString: number.objCType)) ? String(number.doubleValue) : number.stringValue
}

private func digest(_ value: Any) throws -> String {
    SHA256.hash(data: Data(try canonical(value).utf8)).map { String(format: "%02x", $0) }.joined()
}

struct Project {
    let directory: URL
    let names: [String]
    let bounds: Batch
    let scene: String
    let fps: Int
    var taskFile: URL { directory.appendingPathComponent("cubix-task.json") }

    init(directory: URL, names: [String], limits: [[Double]]) throws {
        try StartGeometry.validate(EditorScene.load(from: directory))
        self.directory = directory
        self.names = names
        bounds = limits.map { $0.map(Float.init) }
        let files = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
        var hash = SHA256()
        for file in files.sorted(by: { $0.path < $1.path })
        where
            (file.pathExtension == "json" && file.lastPathComponent != "cubix-task.json")
            || file.lastPathComponent == "scene.bin"
        {
            hash.update(data: Data(file.lastPathComponent.utf8))
            hash.update(data: Data(SHA256.hash(data: try Data(contentsOf: file))))
        }
        let key = hash.finalize().map { String(format: "%02x", $0) }.joined()
        let encoded = try JSONEncoder().encode(limits)
        scene = try digest([key, names, try JSONSerialization.jsonObject(with: encoded)] as [Any])
        let doc = try JSONSerialization.jsonObject(
            with: Data(contentsOf: directory.appendingPathComponent("scene.json")))
        guard let fps = (doc as? [String: Any])?["fps"] as? Int, fps > 0 else {
            throw RuntimeError.invalid("scene timing")
        }
        self.fps = fps
    }

    func previous() throws -> Goal? {
        if !FileManager.default.fileExists(atPath: taskFile.path) { return nil }
        struct Saved: Decodable {
            let scene: String
            let task: Goal
            let version: Int
        }
        let saved = try JSONDecoder().decode(Saved.self, from: Data(contentsOf: taskFile))
        guard saved.version == 1, saved.scene == scene else {
            throw ViewerError.load("Scene or joints changed. Save a new snapshot before training.")
        }
        return saved.task
    }

    func configure(_ task: Goal) throws -> URL {
        guard !task.instruction.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
            (1...600).contains(task.horizon), (1...task.horizon).contains(task.hold),
            task.tolerance > 0, task.tolerance <= 1, task.target.count == names.count,
            bounds.indices.allSatisfy({
                Double(bounds[$0][0]) - 1e-6 <= task.target[$0] && task.target[$0] <= Double(bounds[$0][1]) + 1e-6
            })
        else { throw RuntimeError.invalid("instruction, horizon or goal") }
        if let goals = task.objects {
            guard !goals.isEmpty, task.placement == nil, Set(goals.map(\.id)).count == goals.count,
                goals.allSatisfy({
                    (1...200).contains($0.millimeters) && (1...180).contains($0.degrees) && $0.position.z >= 0
                        && $0.relativeTo != $0.id
                })
            else { throw RuntimeError.invalid("Add distinct movable targets with valid tolerances") }
        }
        if let p = task.placement {
            guard task.horizon == 248, (6...30).contains(task.hold), (0...999999).contains(p.seed) else {
                throw RuntimeError.invalid("placement settings")
            }
        }
        let doc: [String: Any] = [
            "scene": scene, "task": try JSONSerialization.jsonObject(with: JSONEncoder().encode(task)),
            "joints": names, "version": 1,
        ]
        let run = directory.appendingPathComponent("experiments/" + (try digest(doc)))
        try FileManager.default.createDirectory(at: run, withIntermediateDirectories: true)
        let data = try JSONSerialization.data(withJSONObject: doc, options: [.sortedKeys, .prettyPrinted])
        for file in [run.appendingPathComponent("task.json"), taskFile] {
            if (try? Data(contentsOf: file)) != data { try data.write(to: file, options: .atomic) }
        }
        return run
    }
}
