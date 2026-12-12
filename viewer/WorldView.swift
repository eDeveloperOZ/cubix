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
            Text("Joint reach").font(.title2.bold())
            TextField("Instruction", text: $w.task.instruction, axis: .vertical)
                .textFieldStyle(.roundedBorder).lineLimit(2...4)
            Text("Describe the goal for people. The targets below determine success.")
                .foregroundStyle(.secondary)
            angles($w.task.target)
            Divider()
            Stepper("Tolerance  " + String(format: "%.2f rad", w.task.tolerance), value: $w.task.tolerance, in: 0.01...0.5, step: 0.01)
            Stepper("Duration  \(w.task.horizon) frames", value: $w.task.horizon, in: 30...600, step: 30)
            Stepper("Hold  \(w.task.hold) final frames", value: $w.task.hold, in: 1...30)
            Button("Save task and demonstrate") { w.attempt { try w.change("Demonstrate") } }
                .buttonStyle(.borderedProminent)
        } else if w.mode == "Demonstrate" {
            Text("Collect episodes").font(.title2.bold())
            Picker("Controller", selection: $w.manual) {
                Text("Script").tag(false)
                Text("Manual").tag(true)
            }.pickerStyle(.segmented).disabled(w.running)
            if w.manual {
                Text("Adjust position commands before or during recording.")
                angles($w.manualTargets)
            } else {
                Text("The reference controller moves toward the goal from the current joint angles.")
            }
            Text("\(w.episodes) recorded · successful episodes join imitation training.")
            Toggle("Record scene RGB", isOn: $w.recordRGB).disabled(w.running)
            launch("Record episode")
        } else if w.mode == "Train" {
            Text("Local training").font(.title2.bold())
            Picker("Method", selection: $w.method) {
                Text("Behavior cloning").tag("Imitation")
                Text("RL · REINFORCE").tag("RL")
            }
            Picker("Parallel worlds", selection: $w.worlds) {
                ForEach([2, 4, 8, 16], id: \.self) { Text("\($0)").tag($0) }
            }.onChange(of: w.worlds) { _, count in w.attempt { try w.preview(count) } }
            if w.method == "RL" {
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
                Text("A fresh simulation of the saved scene. Pull a body to test the controller's response.")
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
                    EditorView(editor: w.editor, catalog: w.catalog)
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
