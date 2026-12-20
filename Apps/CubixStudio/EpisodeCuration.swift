import Foundation

/// Non-destructive episode split/curation tag stored in `curation.json` alongside recordings.
/// Leaving an episode untagged defaults to `.train` so existing v1 folders work unchanged.
enum EpisodeSplit: String, Codable, CaseIterable {
    case train = "train"
    case heldOut = "held_out"
    case excluded = "excluded"

    var label: String {
        switch self {
        case .train: "Train"
        case .heldOut: "Held-out"
        case .excluded: "Excluded"
        }
    }
}

enum EpisodeCuration {
    static func file(in run: URL) -> URL { run.appendingPathComponent("curation.json") }

    static func read(in run: URL) -> [String: EpisodeSplit] {
        let url = file(in: run)
        guard FileManager.default.fileExists(atPath: url.path),
            let data = try? Data(contentsOf: url),
            let decoded = try? JSONDecoder().decode([String: EpisodeSplit].self, from: data)
        else { return [:] }
        return decoded
    }

    static func split(for base: URL) -> EpisodeSplit {
        read(in: base.deletingLastPathComponent())[base.lastPathComponent] ?? .train
    }

    static func set(_ split: EpisodeSplit, for base: URL) throws {
        let run = base.deletingLastPathComponent()
        var map = read(in: run)
        if split == .train {
            map.removeValue(forKey: base.lastPathComponent)
        } else {
            map[base.lastPathComponent] = split
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .prettyPrinted]
        try encoder.encode(map).write(to: file(in: run), options: .atomic)
    }
}
