import AppKit
import CryptoKit
import SteelViewer
import SteelViewerRender
import SwiftUI

@MainActor
final class Workspace: NSObject, ObservableObject, NSWindowDelegate {
    let world: World
    var editor: SceneEditor { world.editor }
    @Published var catalog: EditorCatalog
    var base: URL { world.projects.deletingLastPathComponent() }
    var recentFile: URL { base.appendingPathComponent("Recent.json") }
    @Published var location: URL?
    @Published var recent = [URL]()
    @Published var index = WorkspaceIndex()
    @Published var records = [ModelRecord]()
    @Published var original: ModelRecord?
    @Published private(set) var testingCurrentLayout = false
    private var reviewedWeights: SHA256.Digest?
    @Published private(set) var comparison = [StartLayout: EvaluationResult]()
    @Published var documentID = UUID()
    @Published var loading = false
    @Published var pendingFields = false
    @Published var observer = "scene"
    @Published var cameraSelection: String?
    @Published var camerasChanged = false
    @Published var buildViews = [Viewpoint]()
    @Published var example = false
    private var previousSelection: UUID?
    @Published var placementNotice: String?
    var stageClickCount = 0
    var buildOrbit: OrbitCamera?
    private var savedGoal: Data?
    private var closer: NSWindowDelegate?
    private var backSelection: UUID?
    private var backMode = "Build"
    private var backCamera = "scene"
    private var backOrbit: OrbitCamera?

    init(_ world: World) {
        self.world = world
        catalog = world.catalog
        super.init()
        world.navigateWorkspace = { [weak self] mode in try self?.switchMode(mode) }
        world.saveWorkspace = { [weak self] in try self?.persist() }
        world.didEvaluate = { [weak self] passed, reward in
            guard let self, let record = self.original else { return }
            // A staged experiment can contain sibling models. Keep review pinned
            // to the chosen checkpoint even after the runtime refreshes its list.
            self.world.policies = [record.method]
            guard self.world.selected == record.method, !self.world.varyEvaluation, reward.isFinite else { return }
            let slot: StartLayout =
                self.world.experiment?.usedShuffledRGB == true ? .shuffledControl :
                (self.testingCurrentLayout ? .current : .original)
            self.comparison[slot] = EvaluationResult(success: passed == 1, reward: reward)
        }
        if let data = try? Data(contentsOf: recentFile),
            let paths = try? JSONDecoder().decode([String].self, from: data)
        {
            recent = paths.map { URL(fileURLWithPath: $0) }.filter { FileManager.default.fileExists(atPath: $0.path) }
        }
    }

    var title: String { location?.lastPathComponent ?? (isTemplate ? "SO-101 template" : "Untitled") }
    @Published private var isTemplate = false
    var goalData: Data? {
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        return try? encoder.encode(world.task)
    }
    var dirty: Bool {
        original == nil
            && (pendingFields || camerasChanged || editor.saveStatus == .modified || (world.mode == "Task" && savedGoal != goalData))
    }
    var saveLabel: String {
        if original != nil { return testingCurrentLayout ? "Read only · Current poses" : "Read only · Original" }
        if dirty { return "Unsaved changes" }
        return location == nil ? "New project" : "Saved · v\(index.versions.count)"
    }

    func perform(_ action: () throws -> Void) {
        guard !world.running, !loading else { return }
        do { try action() }
        catch let conflict as StartGeometry.Conflict {
            placementNotice = conflict.description
            world.status = "Position unchanged"
        }
        catch { world.issue = StartGeometry.message(error) }
    }

    func template() {
        perform {
            guard editor.scene.isEmpty else { return }
            let arm = try SceneEditor.importRobot(at: world.library.arm)
            try editor.addObject(EditorCatalog.table)
            try editor.addRobot(arm, name: "SO-101", catalogSource: CatalogRobotAssets.so101.upstreamModel)
            try editor.addObject(EditorCatalog.cube)
            if let bowl = world.library.objects.first { try editor.addObject(bowl) }
            editor.select(nil)
            isTemplate = true
            OrbitCamera(VisualCamera(target: SIMD3(0.08, 0, 0.36), distance: 0.98, azimuth: -0.94, elevation: 0.39))
                .apply(to: editor.stage.renderer)
            world.status = "Select an object to edit it · Open Task to define a goal"
        }
    }

    func add(_ robot: EditorCatalog.Robot) {
        guard !loading else { return }
        loading = true
        Task {
            defer { loading = false }
            do {
                let asset =
                    robot.id == EditorCatalog.so101.id
                    ? try SceneEditor.importRobot(at: world.library.arm) : try await robot.load()
                try editor.addRobot(asset, name: robot.name, catalogSource: robot.assets?.upstreamModel)
                catalog.remember(robot)
            } catch { world.issue = StartGeometry.message(error) }
        }
    }
    func importRobot() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.xml]
        if panel.runModal() == .OK, let url = panel.url { add(EditorCatalog.Robot(file: url)) }
    }
    func exportScene() {
        if let url = destination("Steel Scene") {
            perform {
                try checkFields()
                if let location { try WorkspaceIndex.requireSeparate(url, from: location) }
                try editor.scene.save(to: url)
            }
        }
    }
    func showDatasets() {
        if let url = original?.run ?? world.experiment?.run { NSWorkspace.shared.open(url) }
    }
    func play() {
        perform {
            try checkFields()
            previousSelection = editor.selectedID
            try editor.togglePreview()
        }
    }
    func previewOff() {
        if editor.preview != nil {
            perform {
                try editor.togglePreview()
                editor.select(previousSelection)
            }
        }
    }

    func camera(_ id: String) {
        perform {
            if world.mode == "Build" { try setBuildView(id) } else { try world.selectCamera(id) }
        }
    }

    func checkFields() throws {
        guard !pendingFields else { throw ViewerError.load("Apply or revert the transform first.") }
    }
    func navigate(_ mode: String) { perform { try switchMode(mode) } }

    func switchMode(_ next: String) throws {
        guard next != world.mode, original == nil else { return }
        try checkFields()
        previewOff()
        if world.mode == "Build" {
            try StartGeometry.validate(editor.scene)
            guard !editor.scene.isEmpty else { throw ViewerError.load("Add a robot or use the SO-101 template first.") }
            try persist()
            let orbit = observer == "scene" ? nil : buildOrbit
            editor.stage.beforeFrame = nil
            orbit?.apply(to: editor.stage.renderer)
            try world.begin()
            if let draft = index.blankGoal, draft.objects?.isEmpty == true,
                draft.target.count == world.joints.count, draft.placement == nil
            {
                world.task = draft
            }
            savedGoal = goalData
            if observer != "scene", world.viewpoints.contains(where: { $0.id == observer }) {
                try world.selectCamera(observer)
            }
        }
        if world.mode == "Task", next != "Task" {
            if next == "Build" && world.task.objects?.isEmpty != true {
                // World.change allows returning to the editor even for an invalid task.
                if index.blankGoal != nil { try persist() }
            } else {
                try persist()
            }
        }
        if next == "Train" { world.inputCamera = world.cameraID }
        if world.n == 1, world.cameraID == "scene", let stage = world.stage {
            world.orbit = OrbitCamera(renderer: stage.renderer)
        }
        if next == "Build" {
            observer = world.cameraID
            buildOrbit = observer == "scene" ? nil : world.orbit
            world.orbit?.apply(to: editor.stage.renderer)
        }
        if world.task.objects?.isEmpty == true && next != "Build" && next != "Task" {
            guard next == "Evaluate" || next == "Demonstrate" else {
                throw ViewerError.load("Set a goal in Task before training.")
            }
            // An empty draft has no experiment. History remains available independently.
            try world.preview(1)
            world.mode = next
            world.policies = []
            world.selected = ""
            world.episodes = 0
            refresh()
            if next == "Demonstrate" {
                world.status = "Browse recordings or define a goal in Task."
            } else {
                world.status = records.isEmpty
                    ? "No saved models yet. Define a goal in Task." : "Choose a saved model to evaluate."
            }
            return
        }
        try world.change(next)
        refresh()
    }

    func refresh() {
        guard !world.running, let location else { return }
        do { records = try index.records(in: location) } catch { world.issue = StartGeometry.message(error) }
    }
    func remember(_ url: URL) throws {
        recent = [url] + recent.filter { $0.path != url.path }.prefix(9)
        try JSONEncoder().encode(recent.map(\.path)).write(to: recentFile, options: .atomic)
    }
    func automatic() -> URL {
        base.appendingPathComponent("Workspaces/Untitled " + UUID().uuidString.prefix(8))
    }

    func persist(to destination: URL? = nil) throws {
        guard original == nil else { throw ViewerError.load("Create a working copy to edit this experiment.") }
        try checkFields()
        let root = destination ?? location ?? automatic()
        var next = index
        if let location, let destination { try WorkspaceIndex.requireSeparate(destination, from: location) }
        if location == nil || destination != nil { try WorkspaceIndex.create(root, copying: location) }
        if world.mode == "Task", destination != nil, location != nil, let id = next.active,
            world.task.objects?.isEmpty != true
        {
            let copy = try Project(
                directory: WorkspaceIndex.scene(id, in: root),
                names: world.joints.map { "\($0.robot)/\($0.name)" },
                limits: world.joints.map { [$0.range.lowerBound, $0.range.upperBound] })
            _ = try copy.configure(world.task)
            next.blankGoal = nil
        } else if world.mode == "Task" {
            if world.task.objects?.isEmpty == true {
                next.blankGoal = world.task
            } else {
                try world.saveTask()
                next.blankGoal = nil
            }
        }
        if editor.scene.isEmpty {
            next.active = nil
            next.blankGoal = nil
        } else if editor.saveStatus == .modified || next.active == nil {
            let id = UUID()
            let folder = WorkspaceIndex.scene(id, in: root)
            try FileManager.default.createDirectory(
                at: folder.deletingLastPathComponent(), withIntermediateDirectories: true)
            try editor.scene.save(to: folder)
            if let old = index.active {
                let views = WorkspaceIndex.scene(old, in: root).appendingPathComponent("cameras")
                if FileManager.default.fileExists(atPath: views.path) {
                    try FileManager.default.copyItem(at: views, to: folder.appendingPathComponent("cameras"))
                }
            }
            next.versions.append(id)
            next.active = id
            next.blankGoal = nil
        }
        let selected = editor.selectedID
        next.selection = selected
        if world.mode == "Build" {
            next.camera = observer
            next.orbit = SavedCamera(
                (observer == "scene" ? nil : buildOrbit)?.orbit ?? OrbitCamera(renderer: editor.stage.renderer).orbit)
        } else {
            next.camera = world.cameraID
            if world.n == 1, world.cameraID == "scene", let stage = world.stage {
                next.orbit = SavedCamera(OrbitCamera(renderer: stage.renderer).orbit)
            } else if let orbit = world.orbit {
                next.orbit = SavedCamera(orbit.orbit)
            }
        }
        if world.mode == "Build", let version = next.active, camerasChanged {
            try writeCameras(in: WorkspaceIndex.scene(version, in: root))
        }
        try next.write(to: root)
        camerasChanged = false
        if world.mode == "Build" && next.active != index.active {
            world.experiment = nil
            world.project = nil
        }
        if destination != nil && location != nil {
            let mode = world.mode
            try load(root)
            editor.select(selected)
            if mode != "Build" { try switchMode(mode) }
            return
        }
        if let id = next.active {
            let folder = WorkspaceIndex.scene(id, in: root)
            if editor.savedFolder?.path != folder.path {
                let orbit = OrbitCamera(renderer: editor.stage.renderer)
                try editor.openScene(editor.scene, from: folder)
                orbit.apply(to: editor.stage.renderer)
                editor.select(selected)
            }
            world.managedScene = folder
        } else if editor.saveStatus == .modified {
            try editor.newScene()
        }
        index = next
        location = root
        savedGoal = goalData
        try remember(root)
        refresh()
    }

    func destination(_ name: String) -> URL? {
        let panel = NSSavePanel()
        panel.title = "Choose a new folder"
        panel.nameFieldStringValue = name
        panel.canCreateDirectories = true
        return panel.runModal() == .OK ? panel.url : nil
    }
    @discardableResult func save(asCopy: Bool = false) -> Bool {
        do {
            if asCopy || location == nil {
                guard let url = destination(asCopy ? title + " copy" : title) else { return false }
                if original != nil { try fork(url) } else { try persist(to: url) }
            } else {
                try persist()
            }
            return true
        } catch {
            world.issue = StartGeometry.message(error)
            return false
        }
    }
    func confirm() -> Bool {
        guard !world.running, !loading else {
            world.issue = "Stop the active operation before closing the project."
            return false
        }
        guard dirty else { return true }
        let alert = NSAlert()
        alert.messageText = "Save changes to “\(title)”?"
        for name in ["Save", "Cancel", "Discard Changes"] { alert.addButton(withTitle: name) }
        switch alert.runModal() {
        case .alertFirstButtonReturn: return save()
        case .alertThirdButtonReturn: return true
        default: return false
        }
    }
    func open(_ url: URL? = nil) {
        if let url {
            if confirm() { perform { try load(url) } }
        } else {
            let panel = NSOpenPanel()
            panel.canChooseFiles = false
            panel.canChooseDirectories = true
            panel.title = "Choose a Cubix project or Steel scene folder"
            if panel.runModal() == .OK, let url = panel.url { open(url) }
        }
    }
    func newProject() {
        if confirm() { perform { try reset(nil, WorkspaceIndex()) } }
    }
    func load(_ source: URL) throws {
        let url = source.standardizedFileURL.resolvingSymlinksInPath()
        if FileManager.default.fileExists(atPath: WorkspaceIndex.manifest(url).path) {
            try WorkspaceIndex.verifyTree(url)
            try reset(url, WorkspaceIndex.read(url))
        } else {
            _ = try EditorScene.load(from: url)
            let root = automatic()
            try reset(root, WorkspaceIndex.wrap(url, in: root))
            world.status = "Opened an independent copy of the original scene."
        }
    }
    func reset(_ root: URL?, _ manifest: WorkspaceIndex) throws {
        placementNotice = nil
        previewOff()
        if let root, let id = manifest.active {
            let scene = WorkspaceIndex.scene(id, in: root)
            try editor.openScene(EditorScene.load(from: scene), from: scene)
            world.managedScene = scene
            try world.loadCameras(scene)
        } else {
            try editor.newScene()
            world.managedScene = nil
            world.bookmarks = []
        }
        camerasChanged = false
        cameraSelection = nil
        buildViews = []
        world.inputCamera = "scene"
        world.recordRGB = false
        world.varyEvaluation = false
        world.policies = []
        world.episodes = 0
        world.selected = ""
        observer = manifest.camera ?? "scene"
        buildOrbit = observer == "scene" ? nil : manifest.orbit?.camera
        manifest.orbit?.camera.apply(to: editor.stage.renderer)
        editor.select(manifest.selection.flatMap { editor.scene.entity($0)?.kind == .robot ? nil : $0 })
        editor.stage.beforeFrame = nil
        world.stage = nil
        world.session = nil
        world.project = nil
        world.experiment = nil
        world.mode = "Build"
        world.cameraID = "scene"
        world.pickingTarget = nil
        world.step = 0
        world.status = "Add a robot or object · Play to preview physics"
        original = nil
        testingCurrentLayout = false
        reviewedWeights = nil
        comparison.removeAll()
        index = manifest
        location = root
        documentID = UUID()
        isTemplate = false
        records = []
        if let root {
            try remember(root)
            refresh()
        }
    }
    func repairCopy(_ record: ModelRecord) {
        guard confirm() else { return }
        perform {
            let url = automatic()
            try reset(url, WorkspaceIndex.wrap(record.scene, in: url))
            world.status = "Working copy · Adjust the starting layout in Build"
        }
    }
    func review(_ record: ModelRecord) { perform { try inspect(record) } }
    func testLayout(_ record: ModelRecord) { perform { try inspect(record, currentLayout: true) } }
    func inspect(_ record: ModelRecord, currentLayout: Bool = false) throws {
        guard let root = location else { return }
        if original == nil {
            if dirty { try persist() }
            backMode = world.mode
            backSelection = editor.selectedID
            backCamera = world.mode == "Build" ? observer : world.cameraID
            backOrbit = world.mode == "Build" ? OrbitCamera(renderer: editor.stage.renderer) : world.orbit
        }
        guard !world.running, records.contains(where: {
            $0.id == record.id && $0.run == record.run && $0.scene == record.scene && $0.method == record.method
        }) else { throw ViewerError.load("Select a saved experiment in this project.") }
        if currentLayout, let active = index.active {
            try StartGeometry.validate(EditorScene.load(from: WorkspaceIndex.scene(active, in: root)))
        }
        let copy = try record.stage(in: world.folder)
        do {
            let scene = try EditorScene.load(from: copy)
            world.mode = "Build"
            world.stage = nil
            world.session = nil
            editor.stage.beforeFrame = nil
            try editor.openScene(scene, from: copy)
            if currentLayout || record.scene.lastPathComponent == index.active?.uuidString {
                index.orbit?.camera.apply(to: editor.stage.renderer)
            }
            world.managedScene = copy
            try world.change("Evaluate")
            guard let experiment = world.experiment, experiment.run.lastPathComponent == record.run.lastPathComponent,
                world.policies.contains(record.method)
            else { throw ViewerError.load("Experiment identity mismatch") }
            _ = try experiment.load(record.method)
            if currentLayout {
                guard let active = index.active else { throw ViewerError.load("Save a scene in Build first.") }
                try useCurrentLayout(WorkspaceIndex.scene(active, in: root), for: experiment)
            }
            // Retraining can replace weights without changing their path.
            let staged = experiment.run.appendingPathComponent(record.method + ".safetensors")
            let digest = try SHA256.hash(data: Data(contentsOf: staged, options: .mappedIfSafe))
            if original?.id != record.id || reviewedWeights != digest { comparison.removeAll() }
            reviewedWeights = digest
            world.varyEvaluation = false
            testingCurrentLayout = currentLayout
            world.selected = record.method
            world.policies = [record.method]
            original = record
        } catch {
            try load(root)
            if backMode == "Evaluate" { try switchMode("Evaluate") }
            throw error
        }
    }
    func returnToCurrent() {
        perform {
            guard let location else { return }
            try load(location)
            editor.select(backSelection)
            backOrbit?.apply(to: editor.stage.renderer)
            observer = backCamera
            if backMode != "Build" { try switchMode(backMode) }
        }
    }
    func fork(_ url: URL) throws {
        guard !testingCurrentLayout, original != nil, let scene = world.project else { throw ViewerError.load("Choose an experiment") }
        if let location { try WorkspaceIndex.requireSeparate(url, from: location) }
        try reset(url, WorkspaceIndex.wrap(scene, in: url))
        try switchMode("Evaluate")
    }
    func windowShouldClose(_ sender: NSWindow) -> Bool { confirm() }
    func windowWillClose(_ notification: Notification) { closer?.windowWillClose?(notification) }

    func install(_ window: NSWindow) {
        installMenus(window)
        closer = window.delegate
        window.delegate = self
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.backgroundColor = NSColor(calibratedWhite: 0.16, alpha: 1)
        if let command = ProcessInfo.processInfo.environment["CUBIX_WORKSPACE_CHECK"] {
            window.setContentSize(NSSize(width: 1152, height: 720))
            switch command {
            case "watchWindow", "compareWindow": exerciseReview(window, mode: command)
            case "templateClick", "emptyClick": exerciseTemplate(window, empty: command == "emptyClick")
            case "typing": checkTyping(window)
            case "ui": exerciseUI(window)
            case "tour", "quick": exerciseMotion(command)
            case "rimFeedback":
                Task { @MainActor in
                    try? await Task.sleep(for:.seconds(0.75))
                    let before = self.editor.scene.entities.map(\.position)
                    self.perform { try self.tryRimClick() }
                    guard self.world.status == "Position unchanged",
                          self.placementNotice?.contains("Position unchanged. Cube intersects Bowl.") == true,
                          before == self.editor.scene.entities.map(\.position) else { return }
                    self.capture(window,name:command,delay:0.6)
                }
            case "cavity", "warning", "screen", "evaluate", "empty","layoutScreen","cameraUI","prop","goalUI": capture(window, name: command)
            default: break
            }
        }
    }
}
