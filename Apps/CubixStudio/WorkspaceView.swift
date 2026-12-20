import AppKit
import Scene
import SteelViewer
import SteelViewerRender
import SwiftUI

extension Color {
    init(cubix hex: Int) {
        self.init(
            .sRGB, red: Double(hex >> 16) / 255, green: Double((hex >> 8) & 255) / 255,
            blue: Double(hex & 255) / 255)
    }
    static let chrome = Color(cubix: 0x292c32)
    static let panel = Color(cubix: 0x24262b)
    static let graphite = Color(cubix: 0x1b1c20)
    static let detail = Color(cubix: 0xbec3cd)
}

enum StudioMode: String, CaseIterable {
    case build = "Build"
    case task = "Task"
    case demonstrate = "Demonstrate"
    case train = "Train"
    case evaluate = "Evaluate"

    var tint: Color {
        switch self {
        case .build: Color(cubix: 0x8cbaff)
        case .task: Color(cubix: 0xffa568)
        case .demonstrate: Color(cubix: 0xff808b)
        case .train: Color(cubix: 0xffda67)
        case .evaluate: Color(cubix: 0x77df98)
        }
    }
    var icon: String {
        switch self {
        case .build: "pencil"
        case .task: "target"
        case .demonstrate: "record.circle"
        case .train: "chart.xyaxis.line"
        case .evaluate: "checkmark.circle"
        }
    }
}

@MainActor
struct WorkspaceView: View {
    @ObservedObject var desk: Workspace
    @ObservedObject var w: World
    @ObservedObject var s: Studio
    @ObservedObject var editor: SceneEditor
    @ViewState var showLeft = true
    @ViewState var showRight = true
    var example: Bool {
        get { desk.example }
        nonmutating set { desk.example = newValue }
    }
    @ViewState var welcome = true
    @ViewState private var playWarning: String?
    private static let mark =
        NSImage(contentsOf: Bundle.main.resourceURL!.appendingPathComponent("cubix-small.png")) ?? NSImage()

    init(_ workspace: Workspace, _ studio: Studio) {
        desk = workspace
        w = workspace.world
        editor = workspace.world.editor
        s = studio
    }

    var mode: StudioMode { StudioMode(rawValue: example ? s.mode : w.mode) ?? .build }
    var blocked: Bool { w.running || w.busy || s.running || s.fitting || desk.loading }
    var edit: Bool { mode == .build && editor.preview == nil }

    var body: some View {
        VStack(spacing: 0) {
            header
            Divider()
            if example {
                StudioView(s: s)
            } else {
                HSplitView {
                    if showLeft {
                        sidebar.frame(minWidth: 178, idealWidth: 210, maxWidth: 350)
                    }
                    canvas.frame(minWidth: 412, maxWidth: .infinity, maxHeight: .infinity)
                        .layoutPriority(1)
                    if showRight {
                        inspector.frame(minWidth: 258, idealWidth: 290, maxWidth: 425)
                    }
                }
                Divider()
                footer
            }
        }
        .frame(minWidth: 960, minHeight: 610)
        .background(Color.graphite)
        .tint(mode.tint)
        .onPreferenceChange(UnappliedTransformPreference.self) { desk.pendingFields = $0 }
        .onChange(of:w.goalSelection) { _, value in if value != nil { showRight = true } }
        .onChange(of: editor.selectedID) { _, selection in
            desk.placementNotice = nil
            if selection != nil { showRight = true }
        }
        .onChange(of: editor.scene.entities.map(\.placement)) { _, _ in desk.placementNotice = nil }
        .onChange(of: editor.error) { _, message in
            if message != nil && w.mode == "Build" { w.status = "Check the selected item" }
        }
        .onChange(of: desk.documentID) { _, _ in
            welcome = true
            example = false
        }
        .onChange(of: w.running) { _, running in if !running { desk.refresh() } }
        .onChange(of:w.editingGoals,initial:true) { _, editing in
            if !editing { w.goalSelection = nil }
            if editing && !w.showingGoal { desk.perform { try w.showTarget(true) } }
        }
        .onChange(of: w.mode) { _, mode in
            desk.placementNotice = nil
            showRight = true
            if mode == "Evaluate" { showLeft = true }
            desk.refresh()
        }
        .alert(
            "Cubix Studio",
            isPresented: Binding(
                get: { w.issue != nil || editor.error != nil },
                set: {
                    if !$0 {
                        w.issue = nil
                        editor.error = nil
                    }
                }
            )
        ) {
            Button("OK") {
                w.issue = nil
                editor.error = nil
            }
        } message: {
            Text(w.issue ?? editor.error ?? "")
        }
    }

    private var header: some View {
        HStack(spacing: 9) {
            Button {
                showLeft.toggle()
            } label: {
                Image(systemName: "sidebar.left")
            }
            .keyboardShortcut("0", modifiers: .command).help("Toggle navigator").disabled(example)
            Divider().frame(height: 22)
            Image(nsImage: Self.mark).resizable().scaledToFit().frame(width: 28, height: 28)
            VStack(alignment: .leading, spacing: 1) {
                Menu {
                    projectCommands
                    Divider()
                    Button("Tabletop demo") {
                        desk.previewOff()
                        example = true
                    }.disabled(desk.original != nil || desk.pendingFields)
                } label: {
                    VStack(alignment: .leading, spacing: 1) {
                        Text(
                            example
                                ? "Tabletop demo" : String(desk.title.prefix(17)) + (desk.title.count > 17 ? "…" : "")
                        ).font(.system(size: 14, weight: .semibold))
                    }.lineLimit(1)
                }.menuStyle(.borderlessButton).fixedSize(horizontal: false, vertical: true)
                    .disabled(blocked || example || editor.preview != nil).fixedSize()
                Text(example ? "Separate example" : desk.saveLabel).font(.system(size: 11)).foregroundStyle(
                    Color.detail)
            }.frame(maxWidth: 154, alignment: .leading).clipped().help(desk.title)
            Spacer(minLength: 1)
            HStack(spacing: 2) {
                ForEach(StudioMode.allCases, id: \.self) { tab in
                    Button {
                        if example { s.mode = tab.rawValue } else { desk.navigate(tab.rawValue) }
                    } label: {
                        HStack(spacing: 6) {
                            Image(systemName: tab.icon).foregroundStyle(tab.tint)
                            Text(tab.rawValue).foregroundStyle(tab == mode ? Color.white : Color.detail)
                        }
                        .font(.system(size: 12, weight: .medium))
                        .padding(.horizontal, 10).frame(height: 32)
                        .background(tab == mode ? tab.tint.opacity(0.17) : Color.clear)
                        .overlay(alignment: .bottom) { if tab == mode { tab.tint.frame(height: 2) } }
                        .clipShape(RoundedRectangle(cornerRadius: 6))
                        .contentShape(Rectangle())
                    }

                    .accessibilityAddTraits(tab == mode ? .isSelected : [])
                    .disabled(blocked || (desk.original != nil && tab != .evaluate))
                }
            }.padding(3).background(Color.graphite, in: RoundedRectangle(cornerRadius: 9))
            Spacer(minLength: 1)
            HStack(spacing: 12) {
                if example {
                    Button("Back to project") { example = false }.disabled(blocked)
                } else if desk.original != nil {
                    Button("Current project") { desk.returnToCurrent() }.disabled(blocked)
                } else {
                    Button {
                        desk.save()
                    } label: {
                        Label("Save", systemImage: "square.and.arrow.down")
                    }
                    .disabled(blocked || editor.preview != nil).help("Save project (⌘S)")
                }
                Button {
                    showRight.toggle()
                } label: {
                    Image(systemName: "sidebar.right")
                }
                .keyboardShortcut("0", modifiers: [.command, .option]).help("Toggle inspector").disabled(
                    example || desk.pendingFields)
            }.frame(minWidth: 150, alignment: .trailing)
        }.padding(.horizontal, 16).frame(height: 56).buttonStyle(.plain).background(Color.chrome)
    }

    @ViewBuilder var projectCommands: some View {
        Button("New Project") { desk.newProject() }
        Button("Open Project or Scene…") { desk.open() }
        Menu("Open Recent") {
            ForEach(desk.recent, id: \.self) { url in
                Button(url.lastPathComponent) { desk.open(url) }
            }
        }.disabled(desk.recent.isEmpty)
        Divider()
        Button("Save Project") { desk.save() }.disabled(desk.original != nil)
        Button("Save Project As…") { desk.save(asCopy: true) }.disabled(desk.testingCurrentLayout)
        Button("Export Steel Scene…") { desk.exportScene() }.disabled(editor.scene.isEmpty || desk.testingCurrentLayout)
        Button("Show in Finder") { NSWorkspace.shared.open(desk.location ?? w.projects) }
    }

    var footer: some View {
        HStack(spacing: 12) {
            let info = Bundle.main.infoDictionary
            let release = info?["CubixRelease"] as? String ?? ""
            let build = info?["CFBundleVersion"] as? String ?? "?"
            Text("Cubix Studio \(release) · Build \(build)")
                .fontWeight(.semibold).fixedSize().layoutPriority(2)
            if !editor.scene.contactSummary.isEmpty {
                Text(editor.scene.contactSummary).foregroundStyle(Color.detail)
                    .help("Saved collision geometry. Stock legacy assets use 4 arm shapes and 3.4 mm walls. Updated assets use 20 and 3.8 mm. Opening a scene keeps its geometry.")
            }
            Divider().frame(height: 14)
            if desk.loading { ProgressView().controlSize(.small) }
            Text(desk.loading ? "Loading robot…" : w.status).lineLimit(1).truncationMode(.tail).help(w.status)
            Spacer()
            Menu {
                projectCommands
            } label: {
                Label("Projects", systemImage: "folder")
            }
            .fixedSize().menuStyle(.borderlessButton)
            Button {
                desk.newProject()
            } label: {
                Label("New project", systemImage: "plus")
            }
        }.font(.system(size: 12)).foregroundStyle(Color.detail).buttonStyle(.plain)
            .padding(.horizontal, 14).frame(height: 32).disabled(blocked || editor.preview != nil)
    }

    func strip<Content: View>(@ViewBuilder _ content: () -> Content) -> some View {
        HStack(spacing: 10) { content() }.padding(.horizontal, 12)
            .frame(maxWidth: .infinity, minHeight: 40, maxHeight: 40, alignment: .leading)
            .background(Color.chrome).font(.system(size: 12, weight: .medium))
    }

    func group(_ name: String) -> some View {
        Text(name.uppercased()).font(.system(size: 10.5, weight: .semibold)).tracking(0.8)
            .foregroundStyle(Color.detail).padding(.leading, 7).padding(.top, 13).padding(.bottom, 4)
    }

    func row(_ name: String, _ icon: String, active: Bool = false, note: String = "", action: @escaping () -> Void)
        -> some View
    {
        Button(action: action) {
            HStack(spacing: 8) {
                Image(systemName: icon).frame(width: 17).foregroundStyle(active ? mode.tint : Color.detail)
                Text(name).lineLimit(1)
                Spacer(minLength: 0)
                if !note.isEmpty { Text(note).font(.system(size: 10.5)).foregroundStyle(Color.detail) }
            }.padding(.horizontal, 9).frame(height: 30).contentShape(Rectangle())
                .background(active ? mode.tint.opacity(0.2) : .clear, in: RoundedRectangle(cornerRadius: 6))
        }.buttonStyle(.plain).help(name)
    }

    func icon(_ item: SceneEntity) -> String {
        if item.kind == .robot { return "move.3d" }
        if item.kind == .table { return "table.furniture" }
        return item.receptacle ? "takeoutbag.and.cup.and.straw" : "cube"
    }

    private var sidebar: some View {
        VStack(spacing: 0) {
            strip {
                Label(mode == .evaluate ? "Experiments" : "Scene", systemImage: "square.3.layers.3d")
                Spacer()
                if edit { additions }
            }
            Divider()
            ScrollView {
                VStack(alignment: .leading, spacing: 1) {
                    if mode == .evaluate {
                        historyList
                    } else {
                        group("Hierarchy")
                        row("Scene", "square.3.layers.3d") { desk.cameraSelection = nil; w.goalSelection = nil; editor.select(nil) }.disabled(desk.pendingFields)
                        HStack {
                            Image(systemName: "square.grid.3x3")
                            Text("Ground plane")
                        }
                        .foregroundStyle(Color.detail).padding(.leading, 23).frame(height: 28)
                        ForEach(editor.scene.entities, id: \.id) { item in
                            let joints = item.model.actuators.count
                            row(
                                item.name, icon(item), active: (w.editingGoals ? w.goalSelection : editor.selectedID) == item.id,
                                note: joints > 0 ? "\(joints) axes" : ""
                            ) {
                                if !desk.pendingFields {
                                    desk.cameraSelection = nil
                                    if w.editingGoals { desk.perform { try w.selectGoal(item.id) } }
                                    else { editor.select(item.id) }
                                }
                                showRight = true
                            }.padding(.leading, 10).disabled(editor.preview != nil)
                            if item.model.bodies.contains(where: { $0.name == "wrist_camera" }) {
                                row("Wrist RGB", "camera",active:(mode == .build ? desk.observer : w.cameraID) == "wrist_" + item.id.uuidString) { desk.camera("wrist_" + item.id.uuidString) }
                                    .padding(.leading, 23).disabled(w.running || mode == .train)
                            }
                        }
                        if mode == .build || !w.bookmarks.isEmpty {
                            group("Cameras")
                            ForEach(Array(w.bookmarks.enumerated()), id: \.element.id) { i, view in
                                if view.archived != true {
                                    row(view.name ?? "Camera \(i+1)", "video", active: mode == .build ? desk.cameraSelection == view.id : w.cameraID == view.id) {
                                        if mode == .build {
                                            editor.select(nil)
                                            desk.cameraSelection = view.id
                                            showRight = true
                                        } else { desk.camera(view.id) }
                                    }.disabled(blocked || desk.pendingFields || mode == .train || editor.preview != nil)
                                }
                            }
                            if edit {
                                row("Add camera", "plus") { desk.perform { try desk.addFixedCamera(); showRight = true } }
                                    .disabled(blocked || desk.pendingFields || editor.scene.isEmpty || desk.observer != "scene")
                                    .help("Save the current orbit as an RGB camera")
                            }
                        }
                    }
                    Divider().padding(.top, 12)
                    group("Project")
                    row(
                        "Experiments", "clock.arrow.circlepath", active: mode == .evaluate,
                        note: String(desk.records.count)
                    ) {
                        desk.navigate("Evaluate")
                    }.disabled(blocked || desk.original != nil)
                    row("Datasets", "folder") { desk.showDatasets() }.disabled(w.project == nil || blocked)
                    if mode == .build {
                        row("Tabletop demo", "play.rectangle") {
                            desk.previewOff()
                            example = true
                        }
                        .disabled(blocked || desk.pendingFields)
                    }
                }.padding(.horizontal, 8)
            }
            if !desk.records.isEmpty && mode == .build {
                Divider()
                Menu("Open saved experiment") {
                    ForEach(desk.records) { record in
                        Button(record.method + " · " + record.subtitle) { desk.review(record) }
                        Button("Repair a copy · " + record.method + " · " + record.subtitle) { desk.repairCopy(record) }
                    }
                }.padding(9).disabled(blocked || editor.preview != nil)
            }
            if !desk.recent.isEmpty {
                Divider()
                VStack(alignment: .leading, spacing: 2) {
                    group("Recent projects")
                    ForEach(Array(desk.recent.prefix(3)), id: \.self) { url in
                        row(url.lastPathComponent, "folder") { desk.open(url) }.disabled(
                            blocked || editor.preview != nil)
                    }
                }.padding(.horizontal, 8).padding(.bottom, 8)
            }
        }.background(Color.panel)
    }

    var historyList: some View {
        VStack(alignment: .leading, spacing: 3) {
            group("Saved experiments")
            if desk.records.isEmpty { Text("No saved models yet.").foregroundStyle(.secondary).padding(8) }
            ForEach(desk.records) { record in
                VStack(alignment: .leading, spacing: 6) {
                    Label(record.method, systemImage: "lock").fontWeight(.medium)
                    Text(record.subtitle).font(.caption).foregroundStyle(Color.detail)
                    Text(record.instruction).lineLimit(2).foregroundStyle(Color.detail)
                    if desk.index.active?.uuidString != record.scene.lastPathComponent {
                        Button("Test current layout") { desk.testLayout(record) }
                            .buttonStyle(.borderedProminent).tint(mode.tint).foregroundStyle(Color.graphite)
                    }
                    Button("Replay original") { desk.review(record) }.buttonStyle(.bordered)
                }.padding(9).frame(maxWidth: .infinity, alignment: .leading)
                    .background(
                        desk.original?.id == record.id ? mode.tint.opacity(0.18) : .white.opacity(0.04),
                        in: RoundedRectangle(cornerRadius: 7))
                    .disabled(blocked)
            }
        }
    }

    var additions: some View {
        Menu {
            ForEach(EditorCatalog.objects + w.library.objects) { object in
                Button(object.name) { desk.perform { try editor.addObject(object) } }
            }
            Divider()
            ForEach(desk.catalog.robots) { robot in Button(robot.name) { desk.add(robot) } }
            Button("Import MJCF…") { desk.importRobot() }
        } label: {
            Image(systemName: "plus")
        }.menuStyle(.borderlessButton).fixedSize().help("Add object or robot")
            .disabled(blocked || desk.pendingFields)
    }

    private var canvas: some View {
        VStack(spacing: 0) {
            strip {
                if edit {
                    Image(systemName: "cursorarrow").foregroundStyle(mode.tint).help(
                        "Click to select or place an object")
                    Button("Duplicate", systemImage: "plus.square.on.square") {
                        desk.perform {
                            try desk.checkFields()
                            try editor.duplicateObject()
                        }
                    }
                    .keyboardShortcut("d").disabled(
                        editor.selectedID.flatMap { editor.scene.entity($0) }?.kind != .object)
                    Button("Delete", systemImage: "trash") {
                        desk.perform {
                            try desk.checkFields()
                            try editor.deleteSelection()
                        }
                    }
                    .keyboardShortcut(.delete, modifiers: [])
                    .disabled(editor.selectedID == nil)
                    Spacer()
                } else if mode == .build {
                    Label("Physics preview", systemImage: "play.circle")
                    Spacer()
                } else {
                    if w.editingGoals {
                        Picker("State",selection:Binding(get:{w.showingGoal},set:{ goal in desk.perform { try w.showTarget(goal) } })) {
                            Text("Start").tag(false)
                            Text("Goal").tag(true)
                        }.labelsHidden().pickerStyle(.segmented).frame(width:140).disabled(desk.pendingFields)
                    } else if desk.original != nil {
                        Label(desk.testingCurrentLayout ? "Current poses · Read only" : "Original · Read only", systemImage: "lock")
                    } else if w.n > 1 {
                        Text("\(w.n) parallel worlds")
                    }
                    Spacer()
                    CameraMenu(w:w)
                }
                if mode == .build { BuildObserver(desk:desk,editor:editor,w:w) }
            }.controlSize(.small)
            Divider()
            if let notice = desk.placementNotice {
                HStack(alignment: .top) {
                    Label(notice, systemImage: "exclamationmark.triangle.fill")
                        .fixedSize(horizontal: false, vertical: true)
                    Spacer()
                    Button("Dismiss", systemImage: "xmark") { desk.placementNotice = nil }
                        .labelStyle(.iconOnly).buttonStyle(.plain)
                }
                .font(.system(size: 13, weight: .medium)).foregroundStyle(Color.orange)
                .padding(12).background(Color.orange.opacity(0.12))
            } else if mode == .build, let warning = edit ? editor.startIssue : playWarning {
                Label {
                    VStack(alignment: .leading, spacing: 3) {
                        Text(edit ? "Start blocked" : "Play · visual overlap").bold()
                        Text(warning).fixedSize(horizontal: false, vertical: true)
                    }
                } icon: {
                    Image(systemName: "exclamationmark.triangle.fill")
                }
                .font(.system(size: 13)).foregroundStyle(Color.orange)
                .padding(12).frame(maxWidth: .infinity, alignment: .leading)
                .background(Color.orange.opacity(0.12))
            }
            ZStack {
                if mode == .build {
                    ViewerCanvas(
                        stage: editor.stage,
                        onDelete: {
                            if edit {
                                desk.perform {
                                    try desk.checkFields()
                                    try editor.deleteSelection()
                                }
                            }
                        },
                        onClick: editor.preview == nil && !editor.scene.isEmpty
                            ? { ray in
                                desk.perform {
                                    try desk.checkFields()
                                    desk.cameraSelection = nil
                                    desk.placementNotice = nil
                                    desk.stageClickCount += 1
                                    try w.clickProp(ray)
                                }
                            } : nil)
                    .allowsHitTesting(!editor.scene.isEmpty)
                    if editor.scene.isEmpty {
                        if welcome {
                            chooser
                        } else {
                            Button("Use SO-101 template") { desk.template() }.controlSize(.large)
                                .background {
                                    if ProcessInfo.processInfo.environment["CUBIX_WORKSPACE_CHECK"] == "emptyClick" { TemplateTarget() }
                                }
                        }
                    } else if edit, let name = editor.selectedName {
                        VStack {
                            Spacer()
                            Text(
                                editor.placementMessage
                                    ?? (editor.placeOnFloor
                                        ? "Click a floor location" : "\(name) selected · Click a surface to place")
                            )
                            .font(.system(size: 12, weight: .medium)).padding(.vertical, 6).padding(.horizontal, 12)
                            .background(.black.opacity(0.72), in: Capsule()).padding(.bottom, 12)
                        }.allowsHitTesting(false)
                    }
                    if edit && desk.observer == "scene" {
                        CameraGuides(desk:desk,w:w).allowsHitTesting(false)
                    }
                } else if w.editingGoals, let stage = w.stage {
                    GoalCanvas(desk:desk,w:w,stage:stage)
                } else if let stage = w.stage {
                    ViewerCanvas(
                        stage: stage,
                        onClick: w.pickingTarget == nil
                            ? nil
                            : { ray in
                                w.attempt { try w.placeTarget(at: ray) }
                            }
                    ).id(ObjectIdentifier(stage))
                }
            }.frame(maxWidth: .infinity, maxHeight: .infinity)
            Divider()
            strip {
                if let preview = editor.preview, mode == .build {
                    SimulationTransport(player: preview) { desk.previewOff() }
                        .task {
                            playWarning = nil
                            while !Task.isCancelled, editor.preview != nil {
                                playWarning = StartGeometry.previewWarning(
                                    editor.scene, slots: editor.bodySlots, displayed: editor.diagnosticPoses)
                                try? await Task.sleep(for: .milliseconds(250))
                            }
                        }
                } else if mode == .build {
                    Label("Edit mode", systemImage: "pencil").foregroundStyle(Color.detail)
                    Spacer()
                    Button("Play", systemImage: "play.fill") { desk.play() }
                        .keyboardShortcut(.space, modifiers: []).disabled(editor.scene.isEmpty || editor.startIssue != nil || blocked)
                    Spacer()
                    Text("Simulation off").foregroundStyle(Color.detail)
                } else {
                    Text(w.running ? (w.busy ? "Processing" : "Running") : "Idle")
                    if w.running {
                        ProgressView(value: Double(w.step), total: Double(w.task.horizon))
                        Button("Stop", role: .destructive) { w.stop() }
                    } else {
                        Spacer()
                        Text("\(w.step) / \(w.task.horizon) frames").monospacedDigit()
                    }
                }
            }
        }
    }

    var chooser: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("New project").font(.title2.bold())
            Text("Start with a floor or explore an editable robot scene.").foregroundStyle(Color.detail)
            HStack(spacing: 10) {
                Button {
                    welcome = false
                } label: {
                    Label("Start empty", systemImage: "square.grid.3x3")
                }
                .background {
                    if ProcessInfo.processInfo.environment["CUBIX_WORKSPACE_CHECK"] == "emptyClick" { TemplateTarget() }
                }
                Button {
                    desk.template()
                } label: {
                    Label("SO-101 template", systemImage: "cube")
                }
                .buttonStyle(.borderedProminent)
                .background {
                    if ProcessInfo.processInfo.environment["CUBIX_WORKSPACE_CHECK"] == "templateClick" { TemplateTarget() }
                }
            }.controlSize(.large)
            Button("Open project…") { desk.open() }.buttonStyle(.link)
        }.padding(20).background(Color.chrome, in: RoundedRectangle(cornerRadius: 14)).shadow(radius: 14, y: 7)
    }

    private var inspector: some View {
        VStack(spacing: 0) {
            strip {
                Label("Inspector", systemImage: "slider.horizontal.3")
                Spacer()
            }
            Divider()
            if mode == .build, let controls = editor.jointControls, editor.preview != nil {
                RobotJointPanel(controls: controls)
            } else {
                ScrollView {
                    VStack(alignment: .leading, spacing: 13) {
                        if edit {
                            if let id = desk.cameraSelection, let camera = w.bookmarks.first(where: { $0.id == id }) {
                                CameraInspector(desk:desk,camera:camera).id(id)
                            } else if let id = editor.selectedID, let item = editor.scene.entity(id) {
                                Label(item.name, systemImage: icon(item)).font(.headline).foregroundStyle(mode.tint)
                                Divider()
                                Label("Transform", systemImage: "move.3d").fontWeight(.medium)
                                if item.kind == .object {
                                    PoseInspector(w:w,item:item,goal:false).id(id)
                                } else { SelectionInspector(editor: editor) }
                                if item.kind == .robot {
                                    Divider()
                                    LabeledContent("Actuators", value: "\(item.model.actuators.count)")
                                    if item.model.bodies.contains(where: { $0.name == "wrist_camera" }) {
                                        Button("Inspect wrist camera") { desk.camera("wrist_" + id.uuidString) }
                                    }
                                }
                            } else {
                                Label("Scene", systemImage: "square.3.layers.3d").font(.headline)
                                LabeledContent("Objects", value: "\(editor.scene.entities.count)")
                                Text("Use + to add objects or import a robot. Select an item to edit its properties.")
                                    .foregroundStyle(Color.detail)
                            }
                        } else if mode != .build {
                            if let record = desk.original {
                                Label(desk.testingCurrentLayout ? "Current layout" : "Original experiment", systemImage: "lock").font(.headline)
                                Text(record.subtitle)
                                Text(record.instruction)
                                if record.method == "Trajectory" {
                                    Text("Fixed joint commands. Replay to measure success from this start.").foregroundStyle(Color.detail)
                                } else if record.method == "Placement" {
                                    Text("The planner uses the start positions to compute a new path with the saved release correction.").foregroundStyle(Color.detail)
                                } else if record.method == "RGB" {
                                    Text("This policy responds to live camera images and joint angles.").foregroundStyle(Color.detail)
                                } else if record.method == "ACT" {
                                    Text("Action-chunked policy with temporal ensembling over live observations.").foregroundStyle(Color.detail)
                                } else if record.method == "PPO" {
                                    Text("Multi-joint actor-critic policy trained with PPO on Metal.").foregroundStyle(Color.detail)
                                }
                                if !desk.comparison.isEmpty && (desk.index.active?.uuidString != record.scene.lastPathComponent || desk.comparison[.shuffledControl] != nil) {
                                    VStack(alignment: .leading, spacing: 6) {
                                        Text("Last fixed runs · reward").font(.caption).foregroundStyle(Color.detail)
                                        LabeledContent("Original", value: desk.comparison[.original]?.summary ?? "—")
                                        if desk.index.active?.uuidString != record.scene.lastPathComponent {
                                            LabeledContent("Current", value: desk.comparison[.current]?.summary ?? "—")
                                        }
                                        if let shuffled = desk.comparison[.shuffledControl] {
                                            LabeledContent("Shuffled RGB", value: shuffled.summary)
                                        }
                                    }.monospacedDigit()
                                }
                                if desk.testingCurrentLayout {
                                    Text("Using object poses from v\(desk.index.versions.count) with the original task, robot and sensors.")
                                    if w.task.objects != nil {
                                        Text("Scene goals stay at their original world coordinates unless marked relative.").foregroundStyle(Color.detail)
                                    }
                                } else {
                                    Button("Create working copy…") { desk.save(asCopy: true) }.disabled(blocked)
                                }
                                Divider()
                            } else if mode != .task && !(mode == .evaluate && w.policies.isEmpty)
                                && !(mode == .demonstrate && w.task.objects?.isEmpty == true) {
                                Text(w.task.instruction).font(.headline)
                                Divider()
                            }
                            if desk.testingCurrentLayout {
                                if w.selected == "RGB" || w.selected == "ACT" {
                                    Toggle("Shuffled-RGB control", isOn: $w.shuffledRGBControl)
                                }
                                PlaybackButton(w.selected == "Trajectory" ? "Play trajectory" : "Play policy") {
                                    w.attempt { try w.run("Evaluate") }
                                }.disabled(blocked)
                            } else if mode == .evaluate && w.policies.isEmpty {
                                if desk.records.isEmpty {
                                    Text("Set a goal in Task and train a controller to run an evaluation.")
                                } else {
                                    Text("Select a saved experiment on the left to test this layout or replay its original scene.")
                                }
                            } else {
                                if mode == .demonstrate && w.task.objects?.isEmpty == true {
                                    Text("Set a goal in Task before recording a new episode.")
                                } else {
                                    WorldOptions(w: w).disabled(w.running && mode != .demonstrate)
                                }
                                if mode == .demonstrate, !w.running, let root = desk.location {
                                    EpisodeBrowser(root: root, versions: desk.index.versions,
                                        current: w.task.objects?.isEmpty == true ? nil : w.experiment?.run, count: w.episodes)
                                        .id(desk.documentID)
                                }
                            }
                        } else {
                            Text("Drag a body to apply a spring force. Stop to restore the authored scene.")
                        }
                    }.padding(15).frame(maxWidth: .infinity, alignment: .leading)
                }
            }
        }.background(Color.panel)
    }
}

private struct SimulationTransport: View {
    @ObservedObject var player: PlayerModel
    let stop: () -> Void
    var body: some View {
        HStack {
            Button("Stop", systemImage: "stop.fill", action: stop)
            Spacer()
            Button {
                player.reset()
            } label: {
                Image(systemName: "arrow.counterclockwise")
            }
            .keyboardShortcut("r", modifiers: []).help("Reset")
            Button {
                player.togglePlaying()
            } label: {
                Image(systemName: player.status.isPlaying ? "pause.fill" : "play.fill")
            }
            .keyboardShortcut(.space, modifiers: []).help("Play or pause")
            Button {
                player.stepOnce()
            } label: {
                Image(systemName: "forward.frame.fill")
            }
            .keyboardShortcut(.rightArrow, modifiers: []).help("Single step")
            Button {
                player.resetCamera()
            } label: {
                Image(systemName: "camera")
            }
            .keyboardShortcut("c", modifiers: []).help("Reset camera")
            Spacer()
            Menu("Speed") {
                ForEach([0.1, 0.25, 0.5, 1, 2, 4], id: \.self) { speed in
                    Button("\(speed.formatted())×") { player.setSpeed(speed) }
                }
            }.fixedSize()
        }.controlSize(.small)
    }
}
