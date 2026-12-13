import Foundation
import Scene
import Solver
import SteelViewer
import SteelViewerRender
import SwiftUI

struct SavedCamera: Codable, Identifiable {
    let id: String
    let target: SIMD3<Float>
    let distance, azimuth, elevation, fov: Float

    var name: String?
    var archived: Bool?

    init(_ orbit: VisualCamera, name: String? = nil, id: String? = nil) {
        self.id = id ?? "fixed_" + UUID().uuidString
        self.name = name
        target = orbit.target
        distance = orbit.distance
        azimuth = orbit.azimuth
        elevation = orbit.elevation
        fov = orbit.fieldOfView
    }

    var camera: OrbitCamera {
        OrbitCamera(VisualCamera(target: target, distance: distance, azimuth: azimuth,
                                elevation: elevation, fieldOfView: fov))
    }
}

@MainActor
struct Viewpoint: Identifiable {
    let id, name: String
    let wrist: Wrist?
    let fixed: OrbitCamera?

    func apply(_ stage: ViewerStage, poses: [Transform]) throws {
        if let wrist { try wrist.apply(stage, poses: poses) }
        else { fixed?.apply(to: stage.renderer) }
    }

    static func mounted(_ scene: EditorScene, model: CompiledScene, arm: URL) throws -> [Viewpoint] {
        var result = [Viewpoint]()
        var offset = 0
        for item in scene.entities {
            defer { offset += item.model.bodies.count }
            guard item.kind == .robot, let local = item.model.bodies.firstIndex(where: { $0.name == "wrist_camera" }) else { continue }
            let body = model.steelBodyOfSceneBody[offset + local]
            let lens = try Wrist(scene: arm, compiled: model, mount: body)
            result.append(Viewpoint(id: "wrist_" + item.id.uuidString, name: item.name + " · Wrist", wrist: lens, fixed: nil))
        }
        return result
    }
}

extension World {
    func loadCameras(_ url: URL) throws {
        let file = url.appendingPathComponent("cameras/views.json")
        bookmarks = FileManager.default.fileExists(atPath: file.path)
            ? try JSONDecoder().decode([SavedCamera].self, from: Data(contentsOf: file)) : []
        cameraID = "scene"
        orbit = OrbitCamera(renderer: editor.stage.renderer)
    }

    func addCamera() throws {
        guard let project, let stage, n == 1, cameraID == "scene", !running else { return }
        let directory = project.appendingPathComponent("cameras")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let saved = SavedCamera(OrbitCamera(renderer: stage.renderer).orbit)
        let next = bookmarks + [saved]
        try JSONEncoder().encode(next).write(to: directory.appendingPathComponent("views.json"), options: .atomic)
        bookmarks = next
        viewpoints.append(Viewpoint(id: saved.id, name: "Camera \(next.count)", wrist: nil, fixed: saved.camera))
        try selectCamera(saved.id)
    }

    func installCameras(_ model: CompiledScene, on stage: ViewerStage) throws {
        viewpoints = try Viewpoint.mounted(scene, model: model, arm: library.arm)
        viewpoints += bookmarks.enumerated().map { i, saved in
            Viewpoint(id: saved.id, name: saved.name ?? "Camera \(i+1)", wrist: nil, fixed: saved.camera)
        }
        if n == 1 {
            orbit?.apply(to: stage.renderer)
            try selectCamera(cameraID)
        }
    }

    func selectCamera(_ id: String) throws {
        guard let stage, let session, n == 1 else { return }
        if cameraID == "scene" { orbit = OrbitCamera(renderer: stage.renderer) }
        stage.beforeFrame = nil
        if id == "scene" {
            orbit?.apply(to: stage.renderer)
        } else {
            guard let pov = viewpoints.first(where: { $0.id == id }) else { throw ViewerError.load("Camera unavailable") }
            try pov.apply(stage, poses: session.bodyPoses())
            stage.beforeFrame = { [weak stage, weak session] in
                guard let stage, let session else { return }
                try? pov.apply(stage, poses: session.bodyPoses())
            }
        }
        cameraID = id
    }
}

@MainActor
struct CameraMenu: View {
    @ObservedObject var w: World
    var editable = true
    var body: some View {
        if w.n == 1 {
            Picker("View", selection: Binding(get: { w.cameraID }, set: { id in w.attempt { try w.selectCamera(id) } })) {
                Text("Orbit").tag("scene")
                ForEach(w.viewpoints.filter { view in
                    view.id == w.cameraID || !w.bookmarks.contains(where: { $0.id == view.id && $0.archived == true })
                }) { Text($0.name).tag($0.id) }
            }.frame(width: 238)
            #if !NATIVE
            if editable && w.cameraID == "scene" && !w.running {
                Button("Add camera") { w.attempt { try w.addCamera() } }
                    .help("Save this angle as a fixed project camera")
            }
            #endif
        }
    }
}

@MainActor
struct BuildCamera: View {
    @ObservedObject var editor: SceneEditor
    let arm: URL
    @ViewState private var current = "scene"
    @ViewState private var orbit: OrbitCamera?
    @ViewState private var mounted = [Viewpoint]()

    private func restore() {
        editor.stage.beforeFrame = nil
        if current != "scene" { orbit?.apply(to: editor.stage.renderer) }
        current = "scene"
    }

    private func select(_ id: String) {
        if id == "scene" { restore(); return }
        guard let pov = mounted.first(where: { $0.id == id }) else { return }
        let stage = editor.stage
        if current == "scene" { orbit = OrbitCamera(renderer: stage.renderer) }
        current = id
        stage.beforeFrame = { [weak stage, weak editor] in
            guard let stage, let editor else { return }
            try? pov.apply(stage, poses: editor.displayedPoses)
        }
    }

    var body: some View {
        Group {
            if !mounted.isEmpty {
                Picker("View", selection: Binding(get: { current }, set: { select($0) })) {
                    Text("Orbit").tag("scene")
                    ForEach(mounted) { Text($0.name).tag($0.id) }
                }.frame(width: 230)
            }
        }
        .onChange(of: editor.scene.entities.map(\.id), initial: true) { _, _ in
            restore()
            mounted = []
            let scene = editor.scene
            guard scene.entities.contains(where: { $0.kind == .robot }) else { return }
            do {
                _ = try SimulationContent.description(scene.description) { model in
                    mounted = try Viewpoint.mounted(scene, model: model, arm: arm)
                    return nil
                }
            } catch { editor.error = String(describing: error) }
        }
        .onDisappear { restore() }
    }
}

extension World {
    var canFitRGB: Bool {
        #if NATIVE
        return task.observation != nil
        #else
        return true
        #endif
    }
}
