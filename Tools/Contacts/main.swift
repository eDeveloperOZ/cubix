import Foundation
import Scene
import SteelViewer

let args = Array(CommandLine.arguments.dropFirst())
func url(_ index: Int) -> URL { URL(fileURLWithPath: args[index]) }
do {
    switch args.first {
    case "--fixture" where args.count == 3:
        try Catalog(url(1)).fixture().save(to: url(2))
    case "--upgrade" where args.count == 4:
        let copy = try Catalog(url(1)).replacingContacts(in: EditorScene.load(from: url(2)))
        try copy.save(to: url(3))
        _ = try EditorScene.load(from: url(3))
    case "--live" where args.count == 4, "--replay" where args.count == 4:
        let input = try JSONDecoder().decode(Input.self, from: Data(contentsOf: url(2)))
        let scene = try args[0] == "--live" ? Catalog(url(1)).fixture() : EditorScene.load(from: url(1))
        try run(scene, input: input, output: url(3))
    default:
        throw RuntimeError.invalid("--fixture catalog out | --upgrade catalog scene out | --replay scene plan out")
    }
} catch {
    print("Contact check failed:", error)
    exit(1)
}
