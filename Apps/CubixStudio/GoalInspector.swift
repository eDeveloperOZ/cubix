import SteelViewer
import SteelViewerRender
import SwiftUI

struct PoseInspector: View {
    @ObservedObject var w: World
    let item: SceneEntity
    let goal: Bool
    @ViewState private var axis = 0
    @ViewState private var position = [String]()
    @ViewState private var rotation = [String]()
    @ViewState private var dimensions = [String]()
    @ViewState private var fixed = false
    @ViewState private var pending = false
    @ViewState private var manual = ProcessInfo.processInfo.environment["CUBIX_WORKSPACE_CHECK"] == "typing"
    @ViewState private var failure: String?

    private func load() {
        let pose = PropPose(item)
        position = Self.text(pose.millimeters)
        rotation = Self.text(pose.angles)
        dimensions = pose.size.map(Self.text) ?? []
        fixed = pose.fixed ?? false
        pending = false
        failure = nil
    }
    private static func text(_ v: SIMD3<Double>) -> [String] {
        [v.x, v.y, v.z].map { $0.formatted(.number.grouping(.never).precision(.fractionLength(0...6))) }
    }
    static func values(_ fields: [String]) throws -> SIMD3<Double> {
        let values = fields.compactMap {
            Double($0.trimmingCharacters(in: .whitespaces).replacingOccurrences(of: ",", with: "."))
        }
        guard values.count == 3, values.allSatisfy(\.isFinite) else {
            throw ViewerError.load("Enter three finite numbers.")
        }
        return SIMD3(values[0], values[1], values[2])
    }
    private func apply(_ action: (inout PropPose) throws -> Void) {
        do {
            var pose = PropPose(item)
            try action(&pose)
            try w.editProp(item.id, pose: pose)
            pending = false
            failure = nil
        } catch {
            failure = StartGeometry.message(error)
            w.status = "Position unchanged"
        }
    }
    private func applyFields() {
        apply { pose in
            pose.millimeters = try Self.values(position)
            pose.angles = try Self.values(rotation)
            if !goal && item.boxSize != nil { pose.size = try Self.values(dimensions) }
            if !goal && item.fixedBase != nil { pose.fixed = fixed }
        }
    }
    private func fields(_ name: String, _ vector: Binding<[String]>) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(name).font(.caption)
            HStack(spacing: 5) {
                ForEach(0..<3) { i in
                    let axis = ["X", "Y", "Z"][i]
                    Text(axis).font(.caption)
                    TextField(
                        axis,
                        text: Binding(
                            get: { vector.wrappedValue.indices.contains(i) ? vector.wrappedValue[i] : "" },
                            set: { value in
                                if vector.wrappedValue.indices.contains(i) {
                                    vector.wrappedValue[i] = value
                                    pending = true
                                }
                            })
                    ).onSubmit { if pending { applyFields() } }.accessibilityLabel(name + " " + axis)
                }
            }
        }
    }
    var body: some View {
        VStack(alignment: .leading, spacing: 9) {
            Picker("Axis", selection: $axis) {
                ForEach(0..<3) { i in Text(["X", "Y", "Z"][i]).tag(i) }
            }.pickerStyle(.segmented)
            HStack {
                Button("−5 mm") { apply { $0.millimeters[axis] -= 5 } }
                Button("+5 mm") { apply { $0.millimeters[axis] += 5 } }
                Spacer()
                Text(PropPose(item).millimeters[axis].formatted(.number.precision(.fractionLength(0...2))) + " mm")
            }.disabled(pending)
            HStack {
                Button("−15°") { apply { $0.angles[axis] -= 15 } }
                Button("+15°") { apply { $0.angles[axis] += 15 } }
                Spacer()
                Text(item.rotationDegrees[axis].formatted(.number.precision(.fractionLength(0...2))) + "°")
            }.disabled(pending)
            DisclosureGroup("Exact transform", isExpanded: $manual) {
                VStack(alignment: .leading, spacing: 8) {
                    Text("World axes · X/Y at the pivot, Z at the lowest collision point. Rotation keeps this height.")
                        .font(.caption).foregroundStyle(.secondary)
                    fields("Position · mm", $position)
                    fields("Rotation · degrees", $rotation)
                    if !goal {
                        if item.boxSize != nil { fields("Box size · mm", $dimensions) }
                        if item.fixedBase != nil {
                            Toggle(
                                "Fixed",
                                isOn: Binding(
                                    get: { fixed },
                                    set: {
                                        fixed = $0
                                        pending = true
                                    }))
                        }
                    }
                    HStack {
                        Button("Apply") { applyFields() }.buttonStyle(.borderedProminent)
                        Button("Revert") { load() }
                    }.disabled(!pending)
                }.padding(.top, 6)
            }
            if !goal { FloorOption(editor: w.editor) }
            if let failure { Text(failure).foregroundStyle(.orange).font(.caption) }
        }.onChange(of: PropPose(item), initial: true) { _, _ in load() }
            .preference(key: UnappliedTransformPreference.self, value: pending)
            .onChange(of: pending) { _, changed in w.unappliedProp = changed }
            .onDisappear { w.unappliedProp = false }
    }
}

private struct FloorOption: View {
    @ObservedObject var editor: SceneEditor
    var body: some View { Toggle("Place through to floor", isOn: $editor.placeOnFloor) }
}

struct GoalInspector: View {
    @ObservedObject var w: World
    var body: some View {
        let goals = w.task.objects ?? []
        VStack(alignment: .leading, spacing: 10) {
            if w.showingGoal, let id = w.goalSelection, let start = w.scene.entity(id) {
                let current = goals.first { $0.id == id }
                Label(start.name, systemImage: "move.3d").font(.headline)
                PoseInspector(w: w, item: current?.apply(to: start) ?? start, goal: true).id(id)
                if let current {
                    GoalTolerance(w: w, target: current)
                }
            } else {
                Text(
                    w.showingGoal
                        ? "Select an object and click a surface. Moving or rotating it adds a target."
                        : "Start is read-only. Switch to Goal to edit the desired poses."
                ).foregroundStyle(.secondary)
            }
            Divider()
            Text("Target order").font(.headline)
            if goals.isEmpty { Text("No targets yet.").foregroundStyle(.secondary) }
            ForEach(Array(goals.enumerated()), id: \.element.id) { i, target in
                HStack(spacing: 6) {
                    Button("\(i+1) · " + (w.scene.entity(target.id)?.name ?? "Object")) {
                        w.attempt { try w.selectGoal(target.id) }
                    }
                    Spacer()
                    Button {
                        w.attempt { try w.moveTarget(target.id, by: -1) }
                    } label: {
                        Image(systemName: "arrow.up")
                    }.disabled(i == 0).help("Earlier")
                    Button {
                        w.attempt { try w.moveTarget(target.id, by: 1) }
                    } label: {
                        Image(systemName: "arrow.down")
                    }.disabled(i == goals.count - 1).help("Later")
                    Button {
                        w.attempt { try w.setObject(target, remove: true) }
                    } label: {
                        Image(systemName: "minus.circle")
                    }.help("Remove target")
                }.controlSize(.small).disabled(w.unappliedProp)
                let refName = target.relativeTo.flatMap { id in w.scene.entity(id)?.name }
                let contactText = target.requireContact == true ? " · contact" : ""
                let frameText = refName.map { " · rel " + $0 } ?? ""
                Text("\(target.millimeters) mm · " + (target.matchRotation ? "\(target.degrees)°" : "any rotation") + frameText + contactText)
                    .font(.caption).foregroundStyle(.secondary)
            }
            Text(
                "Objects must reach their final poses in order and hold them together. Ties count. Optional relative frames track moving supports."
            ).font(.caption).foregroundStyle(.secondary)
            Stepper("Duration  \(w.task.horizon) frames", value: $w.task.horizon, in: 30...600, step: 30)
            Stepper("Hold  \(w.task.hold) frames", value: $w.task.hold, in: 1...min(30, w.task.horizon))
            Button("Save task") { w.attempt { try w.submitTask() } }.disabled(goals.isEmpty)
        }
    }
}

private struct GoalTolerance: View {
    @ObservedObject var w: World
    var target: ObjectGoal
    func binding<T>(_ key: WritableKeyPath<ObjectGoal, T>) -> Binding<T> {
        Binding(
            get: { target[keyPath: key] },
            set: { value in
                guard let i = w.task.objects?.firstIndex(where: { $0.id == target.id }) else { return }
                w.task.objects?[i][keyPath: key] = value
            })
    }
    var body: some View {
        let references = w.scene.entities.filter { $0.id != target.id && $0.model.bodies.count == 1 }
        Picker("Reference", selection: binding(\.relativeTo)) {
            Text("World").tag(Optional<UUID>.none)
            ForEach(references, id: \.id) { entity in
                Text(entity.name).tag(Optional(entity.id))
            }
        }
        Toggle(
            "Require contact",
            isOn: Binding(
                get: { target.requireContact == true },
                set: { enabled in
                    guard let i = w.task.objects?.firstIndex(where: { $0.id == target.id }) else { return }
                    w.task.objects?[i].requireContact = enabled ? true : nil
                })
        )
        Stepper("Position ±\(target.millimeters) mm", value: binding(\.millimeters), in: 1...200)
        Toggle("Match orientation", isOn: binding(\.matchRotation))
        if target.matchRotation { Stepper("Angle ±\(target.degrees)°", value: binding(\.degrees), in: 1...180) }
    }
}

struct GoalCanvas: View {
    @ObservedObject var desk: Workspace
    @ObservedObject var w: World
    let stage: ViewerStage
    var body: some View {
        ZStack(alignment: .bottom) {
            ViewerCanvas(
                stage: stage,
                onClick: w.showingGoal
                    ? { ray in
                        desk.perform {
                            try desk.checkFields()
                            try w.clickProp(ray)
                        }
                    } : nil
            ).id(ObjectIdentifier(stage))
            HStack {
                if let id = w.goalSelection, let name = w.scene.entity(id)?.name, w.showingGoal {
                    Text("\(name) · Click a surface to place")
                    Button("Cancel ⎋") { w.goalSelection = nil }.keyboardShortcut(.cancelAction).disabled(
                        desk.pendingFields)
                } else {
                    Text(w.showingGoal ? "Goal · Select an object to edit its target" : "Start · Read only")
                }
            }.font(.callout).padding(9).background(.black.opacity(0.72), in: Capsule()).padding(.bottom, 12)
        }
    }
}
