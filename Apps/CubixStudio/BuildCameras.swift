import Scene
import SteelViewer
import SteelViewerRender
import SwiftUI
import simd

extension Workspace {
    func refreshBuildViews() throws {
        guard world.mode == "Build" else { return }
        var views = [Viewpoint]()
        let scene = editor.scene
        if scene.entities.contains(where: { $0.kind == .robot }) {
            _ = try SimulationContent.description(scene.description) { compiled in
                views = try Viewpoint.mounted(scene, model: compiled, arm: self.world.library.arm)
                return nil
            }
        }
        views += world.bookmarks.enumerated().compactMap { i, item -> Viewpoint? in
            guard item.archived != true else { return nil }
            return Viewpoint(id: item.id, name: item.name ?? "Camera \(i+1)", wrist: nil, fixed: item.camera)
        }
        buildViews = views
        try setBuildView(views.contains { $0.id == observer } ? observer : "scene")
    }

    func setBuildView(_ id: String) throws {
        let stage = editor.stage
        if id == "scene" {
            stage.beforeFrame = nil
            if observer != "scene" { buildOrbit?.apply(to: stage.renderer) }
            buildOrbit = nil
        } else {
            guard let view = buildViews.first(where: { $0.id == id }) else { throw ViewerError.load("Missing camera") }
            if observer == "scene" || buildOrbit == nil { buildOrbit = OrbitCamera(renderer: stage.renderer) }
            try view.apply(stage, poses: editor.displayedPoses)
            stage.beforeFrame = { [weak editor] in
                guard let editor else { return }
                try? view.apply(editor.stage, poses: editor.displayedPoses)
            }
        }
        observer = id
    }

    func writeCameras(in folder: URL) throws {
        let directory = folder.appendingPathComponent("cameras")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try JSONEncoder().encode(world.bookmarks).write(
            to: directory.appendingPathComponent("views.json"), options: .atomic)
    }

    func addFixedCamera() throws {
        try checkFields()
        guard observer == "scene", editor.preview == nil, !editor.scene.isEmpty else {
            throw ViewerError.load("Frame a scene in Orbit before adding a camera.")
        }
        let item = SavedCamera(
            OrbitCamera(renderer: editor.stage.renderer).orbit, name: "Camera \(world.bookmarks.count+1)")
        world.bookmarks.append(item)
        cameraSelection = item.id
        editor.select(nil)
        camerasChanged = true
        try refreshBuildViews()
    }

    func configureCamera(_ item: SavedCamera, name: String, eye: SIMD3<Float>, target: SIMD3<Float>, fov: Float) throws
    {
        guard let i = world.bookmarks.firstIndex(where: { $0.id == item.id }), editor.preview == nil else { return }
        let delta = eye - target
        let label = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !label.isEmpty,
            !world.bookmarks.contains(where: { $0.id != item.id && $0.archived != true && $0.name == label })
        else {
            throw ViewerError.load("Choose a unique camera name.")
        }
        guard (0.01...500).contains(simd_length(delta)), hypot(delta.x, delta.y) > 1e-5,
            (5...150).contains(fov), simd_length(eye) < 1000, simd_length(target) < 1000
        else {
            throw ViewerError.load("Choose a distinct, non-vertical aim point and a field of view between 5° and 150°.")
        }
        // Never associate an existing recording with a different calibration.
        let old = item.camera.orbit
        if simd_distance(old.eye, eye) < 1e-6 && simd_distance(old.target, target) < 1e-6
            && abs(old.fieldOfView - fov) < 1e-5
        {
            world.bookmarks[i].name = label
        } else {
            let replacement = SavedCamera(VisualCamera(eye: eye, target: target, fieldOfView: fov), name: label)
            world.bookmarks[i].archived = true
            world.bookmarks[i].name = (item.name ?? "Camera \(i+1)") + " · previous \(item.id.suffix(4))"
            world.bookmarks.append(replacement)
            cameraSelection = replacement.id
            if observer == item.id { observer = replacement.id }
        }
        camerasChanged = true
        try refreshBuildViews()
    }
}

@MainActor struct BuildObserver: View {
    @ObservedObject var desk: Workspace
    @ObservedObject var editor: SceneEditor
    @ObservedObject var w: World

    var body: some View {
        Picker("View", selection: Binding(get: { desk.observer }, set: { desk.camera($0) })) {
            Text("Orbit").tag("scene")
            ForEach(desk.buildViews) { Text($0.name).tag($0.id) }
        }.frame(maxWidth: 195)
            .onChange(
                of: editor.scene.entities.map { ($0.id.uuidString + String(describing: $0.fixedBase)) }, initial: true
            ) { _, _ in
                desk.perform { try desk.refreshBuildViews() }
            }
            .onChange(of: editor.preview != nil) { _, _ in desk.perform { try desk.refreshBuildViews() } }
            .onChange(of: desk.documentID) { _, _ in desk.perform { try desk.refreshBuildViews() } }
            .onDisappear { editor.stage.beforeFrame = nil }
    }
}

struct CameraInspector: View {
    @ObservedObject var desk: Workspace
    let camera: SavedCamera
    @ViewState var label = ""
    @ViewState var eye = SIMD3<Float>.zero
    @ViewState var target = SIMD3<Float>.zero
    @ViewState var fov = Float(50)
    @ViewState var edited = false

    private func vector(_ name: String, _ p: Binding<SIMD3<Float>>) -> some View {
        VStack(alignment: .leading) {
            Text(name).font(.caption)
            HStack(spacing: 4) {
                ForEach(0..<3) { i in
                    Text(["X", "Y", "Z"][i]).font(.caption)
                    TextField(
                        "",
                        value: Binding(
                            get: { p.wrappedValue[i] },
                            set: {
                                p.wrappedValue[i] = $0
                                edited = true
                            }),
                        format: .number.precision(.fractionLength(0...3)))
                }
            }
        }
    }
    func load(_ orbit: VisualCamera) {
        eye = orbit.eye * 1000
        target = orbit.target * 1000
        fov = orbit.fieldOfView
    }
    func reset() {
        load(camera.camera.orbit)
        label = camera.name ?? "Camera"
        edited = false
    }
    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Label("Fixed RGB camera", systemImage: "video").font(.headline)
            TextField(
                "Camera name",
                text: Binding(
                    get: { label },
                    set: {
                        label = $0
                        edited = true
                    }))
            vector("Position · mm", $eye)
            vector("Aim at · mm", $target)
            LabeledContent("Vertical FOV · °") {
                TextField(
                    "FOV",
                    value: Binding(
                        get: { fov },
                        set: {
                            fov = $0
                            edited = true
                        }), format: .number
                ).frame(width: 70)
            }
            Button("Use current orbit") {
                load(OrbitCamera(renderer: desk.editor.stage.renderer).orbit)
                edited = true
            }
            .disabled(desk.observer != "scene")
            HStack {
                Button("Apply") {
                    desk.perform {
                        try desk.configureCamera(camera, name: label, eye: eye / 1000, target: target / 1000, fov: fov)
                        edited = false
                    }
                }.buttonStyle(.borderedProminent)
                Button("Revert") { reset() }
            }.disabled(!edited)
            Divider()
            Button(desk.observer == camera.id ? "Return to Orbit" : "Look through camera") {
                desk.camera(desk.observer == camera.id ? "scene" : camera.id)
            }
            Text(
                "Choose the observation in Task. Changing the camera pose preserves earlier recordings with their original calibration."
            ).font(.caption).foregroundStyle(.secondary)
        }.onAppear { reset() }.preference(key: UnappliedTransformPreference.self, value: edited)
    }
}

struct CameraGuides: View {
    @ObservedObject var desk: Workspace
    @ObservedObject var w: World
    var body: some View {
        if !w.bookmarks.isEmpty {
            TimelineView(.periodic(from: .now, by: 1.0 / 24)) { _ in
                let orbit = OrbitCamera(renderer: desk.editor.stage.renderer).orbit
                let bookmarks = w.bookmarks
                let selection = desk.cameraSelection
                Canvas { context, size in
                    let forward = simd_normalize(orbit.target - orbit.eye)
                    let right = simd_normalize(simd_cross(forward, SIMD3<Float>(0, 0, 1)))
                    let up = simd_cross(right, forward)
                    let focal = Float(size.height) / 2 / tan(orbit.fieldOfView * .pi / 360)
                    func point(_ v: SIMD3<Float>) -> CGPoint? {
                        let d = v - orbit.eye
                        let z = simd_dot(d, forward)
                        guard z > 0.005 else { return nil }
                        return CGPoint(
                            x: size.width / 2 + CGFloat(focal * simd_dot(d, right) / z),
                            y: size.height / 2 - CGFloat(focal * simd_dot(d, up) / z))
                    }
                    for camera in bookmarks where camera.archived != true {
                        let lens = camera.camera.orbit
                        let dir = simd_normalize(lens.target - lens.eye)
                        let r = simd_normalize(simd_cross(dir, SIMD3<Float>(0, 0, 1)))
                        let u = simd_cross(r, dir)
                        let length = min(lens.distance * 0.28, 0.18)
                        let half = length * tan(lens.fieldOfView * .pi / 360)
                        let center = lens.eye + dir * length
                        let corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)].compactMap { x, y in
                            point(center + r * (half * Float(x) * 16 / 9) + u * (half * Float(y)))
                        }
                        guard let eye = point(lens.eye), corners.count == 4 else { continue }
                        var path = Path()
                        path.addLines(corners)
                        path.closeSubpath()
                        for corner in corners {
                            path.move(to: eye)
                            path.addLine(to: corner)
                        }
                        context.stroke(path, with: .color(camera.id == selection ? .orange : .blue), lineWidth: 1.6)
                        let caption = context.resolve(
                            Text(camera.name ?? "Camera").font(.caption.bold()).foregroundColor(.white))
                        let bounds = caption.measure(in: size)
                        let tag = CGRect(
                            x: eye.x - bounds.width / 2 - 6, y: eye.y - bounds.height - 9,
                            width: bounds.width + 12, height: bounds.height + 6)
                        context.fill(Path(roundedRect: tag, cornerRadius: 5), with: .color(.black.opacity(0.78)))
                        context.draw(caption, at: CGPoint(x: tag.midX, y: tag.midY))
                    }
                }
            }
        }
    }
}

struct ObservationPicker: View {
    @ObservedObject var w: World
    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            Text("Observations").font(.headline)
            Text("Joint positions").font(.caption)
            Picker("RGB", selection: $w.task.observation) {
                Text("Off").tag(String?.none)
                Text("Default scene").tag(Optional("scene"))
                ForEach(
                    w.viewpoints.filter { view in
                        view.id == w.task.observation
                            || !w.bookmarks.contains(where: { $0.id == view.id && $0.archived == true })
                    }
                ) { Text($0.name).tag(Optional($0.id)) }
            }
            Text("View only changes what you see.").font(.caption).foregroundStyle(.secondary)
        }
    }
}
struct ObservationSummary: View {
    @ObservedObject var w: World
    var body: some View {
        let id = w.task.observation
        let name = id == "scene" ? "Default scene" : w.viewpoints.first { $0.id == id }?.name
        Label(id == nil ? "Joints only" : "Joints + \(name ?? "Missing camera")", systemImage: "video")
        Text("Choose the RGB input in Task.").font(.caption).foregroundStyle(.secondary)
    }
}
