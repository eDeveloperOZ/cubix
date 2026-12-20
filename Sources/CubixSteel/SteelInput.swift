import Assets
import Foundation

// Steel 7b26b77 renamed the native contact laws. Translate only at the
// decoding boundary. Saved scenes, project hashes and mesh paths stay intact.
enum SteelInput {
    typealias Fields = [String: JSONValue]

    static func options(_ original: Fields, file: String = "scene.json") throws -> Fields {
        var fields = original
        func unsupported(_ field: String) -> SteelSceneError {
            SteelSceneError(.invalidValue, file: file, field: field,
                            "Unsupported legacy friction setting. Open a copy with the original Cubix build.")
        }
        // These retired switches appeared even in unmodified editor snapshots.
        let defaults: Fields = [
            "frictionEnabled": .bool(true), "patchWrenchContacts": .bool(false),
            "staticFrictionMaxRecoveryVelocity": .number(0.02),
            "contactFrictionPositionIterations": .number(-1), "contactFrictionGapMax": .string("Infinity"),
            "contactSharedAnchor": .bool(false), "contactFrictionSharedAnchor": .bool(false),
            "freeRigidRollingFriction": .null, "freeRigidTorsionalFriction": .null,
            "contactProbeKernels": .bool(false)
        ]
        for (key, value) in defaults {
            if let saved = fields.removeValue(forKey: key), saved != value { throw unsupported(key) }
        }
        guard let name = fields["frictionModel"]?.stringValue,
              name.hasPrefix("newton") || name == "steelMetal" else {
            if fields["authoredFrictionAnchorBeta"] != nil { throw unsupported("authoredFrictionAnchorBeta") }
            return fields
        }
        let anchor = fields.removeValue(forKey: "authoredFrictionAnchorBeta")
        let model: String
        switch name {
        case "newtonFixedNormal":
            let fallback: JSONValue = fields["contactCompliance"] == .bool(true) ? .number(0) : .number(0.2)
            switch anchor ?? fallback {
            case .number(0): model = "point"
            case .number(0.2): model = "patch"
            default: throw unsupported("authoredFrictionAnchorBeta")
            }
        case "newtonBisection": model = "bisection"
        case "newtonBisectionDeSaxce": model = "bisectionDeSaxce"
        case "newtonCoulombNewton": model = "coulombNewton"
        default: throw unsupported(name)
        }
        if name != "newtonFixedNormal", let anchor, anchor != .number(0) {
            throw unsupported("authoredFrictionAnchorBeta")
        }
        fields["frictionModel"] = .string(model)
        return fields
    }

    static func load(from url: URL) throws -> SteelScene {
        let folder = url.lastPathComponent == "scene.json" ? url.deletingLastPathComponent() : url
        return try load(json: Data(contentsOf: folder.appendingPathComponent("scene.json")),
                        bin: Data(contentsOf: folder.appendingPathComponent("scene.bin"), options: .mappedIfSafe),
                        folder: folder)
    }

    static func load(json: Data, bin: Data, folder: URL) throws -> SteelScene {
        struct Header: Decodable { let steel_metal_solver: Fields? }
        if let saved = try JSONDecoder().decode(Header.self, from: json).steel_metal_solver {
            let mapped = try options(saved)
            if mapped != saved {
                var doc = try JSONDecoder().decode(Fields.self, from: json)
                doc["steel_metal_solver"] = .object(mapped)
                return try SteelScene.load(json: JSONEncoder().encode(doc), bin: bin, folder: folder)
            }
        }
        return try SteelScene.load(json: json, bin: bin, folder: folder)
    }
}
