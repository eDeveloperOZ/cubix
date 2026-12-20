import SwiftUI
import AppKit
import SteelViewer

@MainActor
struct WorldOptions: View {
    @ObservedObject var w: World

    private func angles(_ values: Binding<[Double]>) -> some View {
        ForEach(w.joints.indices, id: \.self) { index in
            let joint = w.joints[index]
            VStack(alignment: .leading, spacing: 3) {
                HStack {
                    Text(joint.name).lineLimit(1).help(joint.robot)
                    Spacer()
                    Text(String(format: "%.3f rad", values.wrappedValue[index])).monospacedDigit()
                }.font(.caption)
                Slider(value: values[index], in: joint.range)
            }
        }
    }

    @ViewBuilder var body: some View {
        if w.mode == "Task" {
            Picker("Goal", selection: Binding(get: { w.task.kind }, set: { kind in
                #if NATIVE
                if w.unappliedProp { w.issue = "Apply or revert the transform first."; return }
                #endif
                w.attempt { try w.choose(kind) }
            })) {
                Text("Scene goal").tag(GoalKind.objects).disabled(w.movable.isEmpty)
                Text("Joint reach").tag(GoalKind.joints)
                if w.defaultPlacement != nil { Text("Pick & place example").tag(GoalKind.placement) }
            }
            TextField("Instruction", text: $w.task.instruction, axis: .vertical)
                .textFieldStyle(.roundedBorder).lineLimit(2...4)
            #if NATIVE
            ObservationPicker(w:w)
            #endif
            if w.task.objects != nil {
                #if NATIVE
                GoalInspector(w:w)
                #else
                ObjectOptions(w:w)
                #endif
            } else if let placement = w.task.placement {
                // A departing SwiftUI subtree may read again after a mode change.
                PlacementOptions(w: w, goal: Binding(get: { w.task.placement ?? placement }, set: { value in
                    if w.task.placement != nil { w.task.placement = value }
                }))
            } else {
                Text("Describe the goal for people. The targets below determine success.")
                    .foregroundStyle(.secondary)
                angles($w.task.target)
                Divider()
                Stepper("Tolerance  " + String(format: "%.2f rad", w.task.tolerance), value: $w.task.tolerance, in: 0.01...0.5, step: 0.01)
                Stepper("Duration  \(w.task.horizon) frames", value: $w.task.horizon, in: 30...600, step: 30)
                Stepper("Hold  \(w.task.hold) final frames", value: $w.task.hold, in: 1...30)
                Button("Save task and demonstrate") { w.attempt { try w.submitTask("Demonstrate") } }
                    .buttonStyle(.borderedProminent)
            }
        } else if w.mode == "Demonstrate" {
            Text("Collect episodes").font(.title2.bold())
            Picker("Controller", selection: $w.manual) {
                Text("Script").tag(false)
                Text("Manual").tag(true)
            }.pickerStyle(.segmented).disabled(w.running || w.task.objects != nil)
            if w.manual {
                Text("Adjust position commands before or during recording.")
                angles($w.manualTargets)
            } else if w.task.placement != nil {
                Text("The arm uses inverse kinematics to grasp the selected cube and release it over the container.")
            } else {
                Text("The reference controller moves toward the goal from the current joint angles.")
            }
            Text("\(w.episodes) recorded · successful RGB episodes can train a visual policy.")
            #if NATIVE
            ObservationSummary(w:w)
            #else
            Toggle("Record RGB from selected view", isOn: $w.recordRGB).disabled(w.running)
            if w.recordRGB {
                Text("Orbit records the default scene camera. Save a custom angle with Add camera. The input stays locked during recording.").font(.caption)
            }
            #endif
            launch("Record episode")
        } else if w.mode == "Train" {
            Text("Local training").font(.title2.bold())
            if w.task.objects != nil {
                Text("Search joint trajectories").font(.headline)
                #if NATIVE
                Text("Try joint commands to reach the object poses in order and hold for \(w.task.hold) steps. Trajectory replays fixed commands. An RGB policy responds to live observations.")
                    .font(.caption)
                #else
                Text("Score each rollout against your ordered object poses. Successful demonstrations can seed the search.")
                #endif
            } else if w.task.placement == nil {
                Picker("Method", selection: $w.method) {
                    Text("Behavior cloning").tag("Imitation")
                    Text("RL · REINFORCE").tag("RL")
                    #if NATIVE
                    Text("RL · PPO").tag("PPO")
                    #endif
                }
            } else {
                Text("Placement · reward search").font(.headline)
                Text("Learn a release offset from simulated grasps. Each world samples the configured reset ranges. No demonstrations required.")
            }
            Picker("Parallel worlds", selection: $w.worlds) {
                ForEach([2, 4, 8, 16], id: \.self) { Text("\($0)").tag($0) }
            }.onChange(of: w.worlds) { _, count in w.attempt { try w.preview(count) } }
            if w.task.kind != .joints {
                Stepper("\(w.rounds) training rounds", value: $w.rounds, in: 2...32)
            } else if w.method == "RL" || w.method == "PPO" {
                Stepper("\(w.rounds) training rounds", value: $w.rounds, in: 2...32)
                Text(
                    w.method == "PPO"
                        ? "Train a multi-joint actor-critic policy with GAE and clipped PPO updates on Metal."
                        : "Learn a feedback gain from tracking error and a bonus for holding the target."
                )
            } else {
                Text("Fit an MLX network to the live scripted batch and successful recorded episodes. Worlds vary the distance to the target.")
            }
            launch("Train on Metal")
            #if NATIVE
            if w.task.objects != nil { TrainingFeedback(w: w) }
            #endif
            Divider()
            Text("RGB & action-chunked imitation").font(.headline)
            Text("Train from successful recordings. RGB reads a live frame before each action; ACT predicts temporally ensembled action chunks.").font(.caption)
            #if NATIVE
            ObservationSummary(w:w)
            #else
            Picker("Input", selection:$w.cameraID) {
                Text("Default scene").tag("scene")
                ForEach(w.viewpoints) { Text($0.name).tag($0.id) }
            }
            #endif
            Button("Train RGB policy") {
                #if NATIVE
                w.fitCamera()
                #else
                w.attempt {
                    _ = try w.request("rgbTrain", ["camera": w.cameraID])
                    w.selected = "RGB"
                }
                #endif
            }.disabled(w.running || w.episodes == 0 || !w.canFitRGB)
            #if NATIVE
            Button("Train ACT policy") {
                w.fitACT()
            }.disabled(w.running || w.episodes == 0)
            #endif
            if w.running { Text("Round \(w.round) · \(w.worlds) worlds") }
        } else {
            #if !NATIVE
            Text("Evaluate").font(.title2.bold())
            #endif
            if w.policies.isEmpty {
                Text("Train a policy for this scene and goal to run an evaluation.")
            } else {
                Picker("Controller", selection: $w.selected) {
                    ForEach(w.policies, id: \.self) { Text($0).tag($0) }
                }
                if w.task.placement != nil && w.selected != "RGB" && w.selected != "ACT" {
                    Toggle("Use a held-out layout", isOn: $w.varyEvaluation)
                    Text("Run from the saved start or a repeatable sample within the task ranges. The arm plans once at reset.")
                } else {
                    Text("A fresh simulation of the saved start. Success is measured against the task.")
                }
                #if NATIVE
                if w.selected == "RGB" || w.selected == "ACT" {
                    Toggle("Shuffled-RGB control", isOn: $w.shuffledRGBControl)
                    Text("Negative control: feeds deterministically permuted recorded frames instead of the live camera.").font(.caption).foregroundStyle(.secondary)
                }
                #endif
                launch(w.selected == "Trajectory" ? "▶  Play trajectory" : "▶  Play policy")
            }
        }
    }

    private func launch(_ title: String) -> some View {
        Button(title) { w.attempt { try w.run(w.mode) } }
            .buttonStyle(.borderedProminent).controlSize(.large).disabled(w.running)
    }

}

@MainActor
struct WorldView: View {
    @ObservedObject var w: World
    @ObservedObject var s: Studio
    @ViewState private var example = false
    private let accent = Color(red: 0.34, green: 0.91, blue: 0.76)

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 12) {
                Image(systemName: "cube.transparent.fill").font(.title).foregroundStyle(accent)
                Text("Cubix Studio").font(.title2.bold())
                Spacer()
                if !example {
                    ForEach(s.modes, id: \.self) { name in
                        Button(name) { w.attempt { try w.change(name) } }
                            .buttonStyle(.plain).padding(.horizontal, 12).padding(.vertical, 8)
                            .background(w.mode == name ? accent.opacity(0.17) : .clear, in: RoundedRectangle(cornerRadius: 8))
                            .foregroundStyle(w.mode == name ? accent : .white)
                    }
                }
                Spacer()
                Button(example ? "Back to project" : "Tabletop demo") {
                    w.attempt {
                        if w.editor.preview != nil { try w.editor.togglePreview() }
                        example.toggle()
                    }
                }
            }.disabled(w.running || s.running || s.fitting).padding(14)
            Divider()
            if example {
                StudioView(s: s)
            } else {
                if w.mode == "Build" {
                    EditorView(editor: w.editor, catalog: w.catalog, library: w.library)
                } else if let stage = w.stage {
                    HStack(spacing: 0) {
                        ViewerCanvas(stage: stage, onClick: w.pickingTarget == nil ? nil : { ray in
                            w.attempt { try w.placeTarget(at: ray) }
                        }).id(ObjectIdentifier(stage))
                        Divider()
                        ScrollView {
                            VStack(alignment: .leading, spacing: 14) {
                                if w.mode != "Task" {
                                    Text(w.task.instruction).font(.headline)
                                    Divider()
                                }
                                WorldOptions(w: w).disabled(w.running && w.mode != "Demonstrate")
                                if w.running {
                                    ProgressView(value: Double(w.step), total: Double(w.task.horizon))
                                    Button("Stop and discard partial episode") { w.stop(); w.status = "Stopped" }
                                }
                            }.padding(20)
                        }.frame(width: 320)
                    }
                }
                Divider()
                HStack {
                    if w.mode == "Build" { BuildCamera(editor: w.editor, arm: w.library.arm) }
                    else { CameraMenu(w: w) }
                    Text(w.status).lineLimit(2)
                    Spacer()
                    Button("Projects in Finder") { NSWorkspace.shared.open(w.project ?? w.projects) }
                }.padding(12)
            }
        }.frame(minWidth: 1040, minHeight: 740)
            .alert("Cubix", isPresented: Binding(get: { w.issue != nil }, set: { if !$0 { w.issue = nil } })) {
                Button("OK") { w.issue = nil }
            } message: { Text(w.issue ?? "") }
    }
}

@MainActor
private struct PlacementOptions: View {
    @ObservedObject var w: World
    @Binding var goal: Placement

    private func axis(_ title: String, _ value: Binding<Int>) -> some View {
        Stepper("\(title)  ±\(value.wrappedValue) mm", value: value, in: 0...50)
    }

    var body: some View {
        Group {
            Picker("Lift", selection: $goal.object) {
                ForEach(w.cubes) { Text($0.name).tag($0.id) }
            }
            Picker("Place inside", selection: $goal.destination) {
                ForEach(w.containers) { Text($0.name).tag($0.id) }
            }
            Picker("Preview", selection: Binding(get: { w.showingGoal }, set: { show in
                w.attempt { try w.preview(1, goal: show) }
            })) {
                Text("Start").tag(false)
                Text("Goal").tag(true)
            }.pickerStyle(.segmented)
            Text("Grasp with both jaws, lift 20 mm, then release within 12 mm of center. Hold still for the final half second.")
                .font(.caption).foregroundStyle(.secondary)
            Divider()
            Text("Randomize each training reset").font(.headline)
            axis("Object X", $goal.cubeX)
            axis("Object Y", $goal.cubeY)
            axis("Container X", $goal.goalX)
            axis("Container Y", $goal.goalY)
            Stepper("Seed  \(goal.seed)", value: $goal.seed, in: 0...999999)
            Text("Use zero to lock an axis. Start and Goal show the original layout.")
                .font(.caption).foregroundStyle(.secondary)
            Button("Save task and train") { w.attempt { try w.submitTask("Train") } }
                .buttonStyle(.borderedProminent)
            Button("Save task") { w.attempt { try w.submitTask() } }
        }
        .onChange(of: [goal.object, goal.destination]) { _, _ in
            if w.showingGoal { w.attempt { try w.preview(1, goal: true) } }
        }
    }
}

@MainActor
private struct ObjectOptions: View {
    @ObservedObject var w: World
    @ViewState private var selection: UUID?

    var body: some View {
        let goals = w.task.objects ?? []
        let current = selection ?? w.movable.first?.id
        Picker("Preview", selection: Binding(get: { w.showingGoal }, set: { show in
            w.attempt { try w.preview(1, goal: show) }
        })) {
            Text("Start").tag(false)
            Text("Goal").tag(true)
        }.pickerStyle(.segmented)
        Text("Apply targets in order. All objects must hold their final poses together. Unlisted objects can move freely.")
            .font(.caption).foregroundStyle(.secondary)
        ForEach(Array(goals.enumerated()), id: \.element.id) { i, goal in
            HStack {
                Button("\(i+1) · " + (w.scene.entity(goal.id)?.name ?? "Missing")) { selection = goal.id }
                Spacer()
                Button("Remove") { w.attempt { try w.setObject(goal, remove: true) } }
            }
        }
        Divider()
        Picker("Edit object", selection: Binding(get: { current }, set: { selection = $0 })) {
            ForEach(w.movable) { Text($0.name).tag(Optional($0.id)) }
        }
        if let current, let item = w.scene.entity(current) {
            let existing = goals.first { $0.id == current }
            PoseFields(w: w, item: item, existing: existing).id(current.uuidString + String(existing != nil))
        }
        Divider()
        Stepper("Duration  \(w.task.horizon) frames", value: $w.task.horizon, in: 30...600, step: 30)
        Stepper("Hold  \(w.task.hold) final frames", value: $w.task.hold, in: 1...30)
        Button("Save task") { w.attempt { try w.submitTask() } }.disabled(goals.isEmpty)
    }
}

@MainActor
private struct PoseFields: View {
    @ObservedObject var w: World
    let item: SceneEntity
    let existing: ObjectGoal?
    @ViewState private var draft: ObjectGoal

    init(w: World, item: SceneEntity, existing: ObjectGoal?) {
        self.w = w
        self.item = item
        self.existing = existing
        _draft = ViewState(initialValue: existing ?? ObjectGoal(item))
    }

    private func fields(_ title: String, _ vector: Binding<SIMD3<Double>>, _ scale: Double) -> some View {
        VStack(alignment: .leading) {
            Text(title).font(.caption)
            HStack {
                ForEach(0..<3) { i in
                    Text(["X","Y","Z"][i]).font(.caption)
                    TextField("0", value: Binding(get: { vector.wrappedValue[i] * scale },
                        set: { vector.wrappedValue[i] = $0 / scale }),
                        format: .number.precision(.fractionLength(0...3))).textFieldStyle(.roundedBorder)
                }
            }
        }
    }

    var body: some View {
        fields("World position · mm", $draft.position, 1000)
        fields("Rotation · degrees", $draft.rotation, 1)
        HStack {
            Button("Flip 180°") {
                let bottom = draft.position.z + draft.apply(to: item).bottomOffset
                draft.rotation.x += draft.rotation.x >= 0 ? -180 : 180
                draft.position.z = max(0,bottom - draft.apply(to: item).bottomOffset)
            }
            Button(w.pickingTarget == nil ? "Place on surface…" : "Cancel placement") {
                if w.pickingTarget != nil { w.pickingTarget = nil }
                else {
                    w.attempt {
                        try w.preview(1, goal: true)
                        w.pickingTarget = draft
                        w.status = "Click a surface to apply this target. The start pose stays unchanged."
                    }
                }
            }
        }
        .onChange(of: existing) { _, value in if let value { draft = value } }
        .onDisappear { if w.pickingTarget?.id == item.id { w.pickingTarget = nil } }
        Stepper("Position ±\(draft.millimeters) mm", value: $draft.millimeters, in: 1...200)
        Toggle("Match rotation", isOn: $draft.matchRotation)
        if draft.matchRotation {
            Stepper("Rotation ±\(draft.degrees)°", value: $draft.degrees, in: 1...180)
        }
        HStack {
            Button(existing == nil ? "Add target" : "Apply target") {
                w.attempt { try w.setObject(draft) }
            }.buttonStyle(.borderedProminent)
            Button("Use start pose") { draft = ObjectGoal(item) }
        }
        if let existing, draft != existing {
            Text("Apply your edits before leaving this object.").font(.caption).foregroundStyle(.orange)
        }
    }
}
