"""Small, checked integration points in build copies of the pinned Steel editor."""

from pathlib import Path
import sys

source, output = map(Path, sys.argv[1:])
output.mkdir(parents=True, exist_ok=True)


def adapt(file, *edits):
    text = (source / file).read_text()
    for old, new in edits:
        if text.count(old) != 1:
            raise RuntimeError(
                f"Incompatible Steel editor in {file}. Use the pinned build."
            )
        text = text.replace(old, new)
    target = output / file
    if not target.exists() or target.read_text() != text:
        target.write_text(text)


adapt(
    "EditorScene.swift",
    (
        "    mutating func remove(_ id: UUID) {",
        """    mutating func duplicate(_ item: SceneEntity) -> UUID {
        let id = addProp(item.name + " copy", model: item.model, half: item.halfFootprint, original: item)
        let i = entities.count - 1
        entities[i].fixedBase = item.fixedBase
        entities[i].rotationDegrees = item.rotationDegrees
        entities[i].boxSize = item.boxSize
        return id
    }

    mutating func remove(_ id: UUID) {""",
    ),
    ("SIMD3(0.15, -0.10, 0)", "SIMD3(0.215, -0.046, 0)"),
)
adapt(
    "SceneEditorWindow.swift",
    (
        "@ViewState var catalog: EditorCatalog",
        """@ViewState var catalog: EditorCatalog
    var library: SceneLibrary? = nil""",
    ),
    (
        'Button("Open…") { openScene() }\n                    .keyboardShortcut("o", modifiers: .command)',
        """Menu("Open") {
                    Button("Scene library…") { openScene() }.keyboardShortcut("o", modifiers: .command)
                    Button("Training projects…") { openScene(at: library?.projects) }
                    Button("Browse…") { openScene(at: nil) }
                }.fixedSize()""",
    ),
    (
        "private func openScene() {",
        """private func openScene() { openScene(at: library?.directory) }

    private func openScene(at location: URL?) {""",
    ),
    (
        'panel.title = "Open a saved editor scene folder"',
        '''panel.directoryURL = location
        panel.title = "Open a saved editor scene folder"''',
    ),
    (
        "let panel = NSSavePanel()",
        """let panel = NSSavePanel()
        panel.directoryURL = library?.directory""",
    ),
    (
        "ForEach(EditorCatalog.objects)",
        "ForEach(EditorCatalog.objects + (library?.objects ?? []))",
    ),
    (
        "let asset = try await robot.load()",
        """let asset: ImportedAsset
            if robot.id == EditorCatalog.so101.id, let library {
                asset = try SceneEditor.importRobot(at: library.arm)
            } else {
                asset = try await robot.load()
            }""",
    ),
    ("import SwiftUI", "import Assets\nimport SwiftUI"),
    (
        'Button("Delete", systemImage: "trash")',
        """Button("Duplicate", systemImage: "plus.square.on.square") {
                        attempt { try editor.duplicateObject() }
                    }.keyboardShortcut("d", modifiers: .command)
                    .disabled(editor.selectedID.flatMap { editor.scene.entity($0) }?.kind != .object)
                    Button("Delete", systemImage: "trash")""",
    ),
)
adapt(
    "SceneEditor.swift",
    (
        "    @Published private(set) var scene = EditorScene()",
        """    private(set) var startIssue: String?
    @Published private(set) var scene = EditorScene() {
        didSet {
            #if NATIVE
            startIssue = StartGeometry.issue(scene)
            #endif
        }
    }""",
    ),
    (
        "try replaceScene(loaded, frameContents: true)",
        "try replaceScene(loaded, frameContents: true, restoring: true)",
    ),
    (
        "private func replaceScene(_ changed: EditorScene, frameContents: Bool = false) throws {",
        """private func replaceScene(_ changed: EditorScene, frameContents: Bool = false, restoring: Bool = false) throws {
        #if NATIVE
        if !restoring && changed.entities.count >= scene.entities.count {
            let moved = changed.entities.count > scene.entities.count ? changed.entities.last?.id : selectedID
            try StartGeometry.validateEdit(changed, moved: moved)
        }
        #endif""",
    ),
    (
        "                    let solverBody = bodies[body]",
        """                    guard bodies.indices.contains(body) else { throw ViewerError.load("Incomplete editor body map.") }
                    let solverBody = bodies[body]""",
    ),
    (
        "        var updated = poses",
        """        #if NATIVE
        try StartGeometry.validateEdit(changed, moved: selectedID)
        #endif
        var updated = poses""",
    ),
    (
        "            let authored = scene",
        """            let authored = scene
            #if NATIVE
            try StartGeometry.validate(authored)
            #endif""",
    ),
    (
        "        let content = try SimulationContent.description(scene.description)",
        """        let content = try SimulationContent.description(scene.description) { compiled in
            self.principal = compiled.principalRotation
            return nil
        }""",
    ),
    (
        "    private var poses: [Transform] = []",
        """    private var poses: [Transform] = []
    // Fast editor placement only updates these poses, not the paused solver.
    private var principal: [simd_quatf] = []
    var diagnosticPoses: [Transform] {
        let current = displayedPoses
        guard current.count == principal.count else { return [] }
        return current.indices.map { i in
            Transform(position: current[i].position, rotation: (current[i].rotation * principal[i].inverse).normalized)
        }
    }
    var bodySlots: [Int] { editPlayer?.session.content.solverBodyOfDescriptionBody ?? [] }
    var displayedPoses: [Transform] {
        preview == nil ? poses : (stage.player.renderScene.shownPoses?.poses() ?? poses)
    }""",
    ),
    (
        "    func deleteSelection() throws {",
        """    func snapshot(at url: URL) throws {
        try scene.save(to: url)
        folderCopy = (url, scene.entities.map(SavedItem.init))
    }

    func duplicateObject() throws {
        guard preview == nil, let selectedID, let item = scene.entity(selectedID),
              item.kind == .object else { return }
        var changed = scene
        let id = changed.duplicate(item)
        try replaceScene(changed)
        select(id)
    }

    func deleteSelection() throws {""",
    ),
)

# Solver settings are stored in the editor document, its standalone scene,
# and each embedded robot or prop. Keep all three readers consistent.
adapt(
    "EditorSolverSettings.swift",
    (
        "        try Self.validate(options: options)",
        """        try Self.validate(options: options)
        let compatible = try SteelInput.options(options, file: "editor.json")""",
    ),
    ("defaultOptions.merging(options)", "defaultOptions.merging(compatible)"),
)
adapt(
    "EditorSceneFolder.swift",
    ("SteelScene.load(json: simulation,", "SteelInput.load(json: simulation,"),
    ("SteelScene.load(json: json,", "SteelInput.load(json: json,"),
)
