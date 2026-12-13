import SwiftUI
import AppKit
import SteelViewer

@MainActor
struct WorldView: View {
    @ObservedObject var w: World
    @ObservedObject var s: Studio
    @ViewState private var example = false
    private let accent = Color(red: 0.34, green: 0.91, blue: 0.76)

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

    @ViewBuilder private var options: some View {
        if w.mode == "Task" {
            Picker("Goal", selection: Binding(get: { w.task.placement != nil }, set: { enabled in
                w.attempt { try w.setPlacement(enabled ? w.defaultPlacement : nil) }
            })) {
                Text("Joint reach").tag(false)
                Text("Place inside").tag(true).disabled(w.defaultPlacement == nil)
            }.pickerStyle(.segmented)
            if w.defaultPlacement == nil {
                Text("For Place inside, add a fixed Cubix SO-101, a movable 30 mm cube and a bowl or tray in Build.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            TextField("Instruction", text: $w.task.instruction, axis: .vertical)
                .textFieldStyle(.roundedBorder).lineLimit(2...4)
            if let placement = Binding($w.task.placement) {
                PlacementOptions(w: w, goal: placement)
            } else {
                Text("Describe the goal for people. The targets below determine success.")
                    .foregroundStyle(.secondary)
                angles($w.task.target)
                Divider()
                Stepper("Tolerance  " + String(format: "%.2f rad", w.task.tolerance), value: $w.task.tolerance, in: 0.01...0.5, step: 0.01)
                Stepper("Duration  \(w.task.horizon) frames", value: $w.task.horizon, in: 30...600, step: 30)
                Stepper("Hold  \(w.task.hold) final frames", value: $w.task.hold, in: 1...30)
                Button("Save task and demonstrate") { w.attempt { try w.change("Demonstrate") } }
                    .buttonStyle(.borderedProminent)
            }
        } else if w.mode == "Demonstrate" {
            Text("Collect episodes").font(.title2.bold())
            Picker("Controller", selection: $w.manual) {
                Text("Script").tag(false)
                Text("Manual").tag(true)
            }.pickerStyle(.segmented).disabled(w.running)
            if w.manual {
                Text("Adjust position commands before or during recording.")
                angles($w.manualTargets)
            } else if w.task.placement != nil {
                Text("The arm uses inverse kinematics to grasp the selected cube and release it over the container.")
            } else {
                Text("The reference controller moves toward the goal from the current joint angles.")
            }
            Text(w.task.placement == nil ? "\(w.episodes) recorded · successful episodes join imitation training." :
                 "\(w.episodes) recorded · reward training runs independently of recordings.")
            Toggle("Record scene RGB", isOn: $w.recordRGB).disabled(w.running)
            launch("Record episode")
        } else if w.mode == "Train" {
            Text("Local training").font(.title2.bold())
            if w.task.placement == nil {
                Picker("Method", selection: $w.method) {
                    Text("Behavior cloning").tag("Imitation")
                    Text("RL · REINFORCE").tag("RL")
                }
            } else {
                Text("Placement · reward search").font(.headline)
                Text("Learn a release offset from simulated grasps. Each world samples the configured reset ranges. No demonstrations required.")
            }
            Picker("Parallel worlds", selection: $w.worlds) {
                ForEach([2, 4, 8, 16], id: \.self) { Text("\($0)").tag($0) }
            }.onChange(of: w.worlds) { _, count in w.attempt { try w.preview(count) } }
            if w.task.placement != nil {
                Stepper("\(w.rounds) training rounds", value: $w.rounds, in: 2...32)
            } else if w.method == "RL" {
                Stepper("\(w.rounds) training rounds", value: $w.rounds, in: 2...32)
                Text("Learn a feedback gain from tracking error and a bonus for holding the target.")
            } else {
                Text("Fit an MLX network to the live scripted batch and successful recorded episodes. Worlds vary the distance to the target.")
            }
            launch("Train on Metal")
            if w.running { Text("Round \(w.round) · \(w.worlds) worlds") }
        } else {
            Text("Evaluate").font(.title2.bold())
            if w.policies.isEmpty {
                Text("Train a policy for this scene and goal to run an evaluation.")
            } else {
                Picker("Policy", selection: $w.selected) {
                    ForEach(w.policies, id: \.self) { Text($0).tag($0) }
                }
                if w.task.placement != nil {
                    Toggle("Use a held-out layout", isOn: $w.varyEvaluation)
                    Text("Run from the saved start or a repeatable sample within the task ranges. The arm plans once at reset.")
                } else {
                    Text("A fresh simulation of the saved scene. Pull a body to test the controller's response.")
                }
                launch("▶  Play policy")
            }
        }
    }

    private func launch(_ title: String) -> some View {
        Button(title) { w.attempt { try w.run(w.mode) } }
            .buttonStyle(.borderedProminent).controlSize(.large).disabled(w.running)
    }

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
                        ViewerCanvas(stage: stage).id(ObjectIdentifier(stage))
                        Divider()
                        ScrollView {
                            VStack(alignment: .leading, spacing: 14) {
                                if w.mode != "Task" {
                                    Text(w.task.instruction).font(.headline)
                                    Divider()
                                }
                                options.disabled(w.running && w.mode != "Demonstrate")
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
            Button("Save task and train") { w.attempt { try w.change("Train") } }
                .buttonStyle(.borderedProminent)
            Button("Save task") { w.attempt { try w.saveTask() } }
        }
        .onChange(of: [goal.object, goal.destination]) { _, _ in
            if w.showingGoal { w.attempt { try w.preview(1, goal: true) } }
        }
    }
}
