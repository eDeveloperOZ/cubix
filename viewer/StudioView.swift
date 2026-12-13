import AppKit
import SwiftUI
import SteelViewer

private let mint = Color(red: 0.34, green: 0.91, blue: 0.76)
private let ink = Color(red: 0.045, green: 0.065, blue: 0.09)
private let panel = Color(red: 0.09, green: 0.115, blue: 0.145)

@MainActor
struct StudioView: View {
    @ObservedObject var s: Studio

    private func button(_ title: String, active: Bool = false, enabled: Bool = true,
                        _ action: @escaping () throws -> Void) -> some View {
        Button { s.attempt(action) } label: {
            Text(title).font(.system(size: 14, weight: .semibold))
                .foregroundStyle(active ? ink : Color.white)
                .padding(.horizontal, 15).frame(height: 36)
                .background(active ? mint : .white.opacity(0.08), in: RoundedRectangle(cornerRadius: 9))
        }.buttonStyle(.plain).disabled(!enabled).opacity(enabled || active ? 1 : 0.45)
    }

    private func caption(_ text: String) -> some View {
        Text(text.uppercased()).font(.system(size: 12, weight: .bold)).tracking(1.5).foregroundStyle(mint)
    }

    private func row(_ key: String, _ value: String) -> some View {
        HStack {
            Text(key).foregroundStyle(.white.opacity(0.7))
            Spacer()
            Text(value).monospacedDigit().bold()
        }
    }

    private func axis(_ i: Int, _ color: Color) -> some View {
        let a = s.config.low[i], b = s.config.high[i]
        let t = CGFloat(s.mm[i] - a) / CGFloat(b - a)
        return VStack(spacing: 6) {
            row(i.isMultiple(of: 2) ? "X" : "Y", "\(s.mm[i]) mm")
            GeometryReader { g in
                ZStack(alignment: .leading) {
                    Capsule().fill(.white.opacity(0.15)).frame(height: 4)
                    Capsule().fill(color).frame(width: g.size.width * t, height: 4)
                    Circle().fill(color).frame(width: 14, height: 14).offset(x: (g.size.width - 14) * t)
                }.frame(height: 20).contentShape(Rectangle())
                    .gesture(DragGesture(minimumDistance: 0).onChanged { event in
                        let fraction = min(1, max(0, event.location.x / max(1, g.size.width)))
                        s.mm[i] = a + Int((fraction * CGFloat(b - a)).rounded())
                        s.result = nil
                        s.message = "Release to update the scene"
                    }.onEnded { _ in s.attempt { try s.reset() } })
            }.frame(height: 20)
            HStack { Text("\(a)"); Spacer(); Text("\(b)") }.font(.caption).foregroundStyle(.secondary)
        }.disabled(s.running)
    }

    @ViewBuilder private var inspector: some View {
        switch s.mode {
        case "Build":
            caption("Cube position")
            axis(0, .orange)
            axis(1, .orange)
            Divider()
            caption("Bowl position")
            axis(2, mint)
            axis(3, mint)
            button("Restore positions", enabled: !s.running) {
                s.mm = [215, -46, 215, 75]
                try s.reset()
            }
        case "Task":
            caption("Pick and place")
            Text("Lift the cube with both fingers and release it over the bowl.")
            row("Minimum lift", String(format: "%.0f mm", s.config.lift_m * 1000))
            row("Continuous grasp", String(format: "%.1f s", s.config.hold_s))
            row("Settled in bowl", String(format: "%.1f s", s.config.settle_s))
            Divider()
            caption("Control")
            row("Joint targets", "6 · radians")
            row("Rate", "\(s.config.fps) Hz")
            row("Substeps", "\(s.config.substeps)")
            Text("The policy sees initial positions. The wrist camera is for inspection.")
        case "Demonstrate":
            caption("Reference trajectories")
            Text("Load a scripted example with its original layout. Play it, then save the measured episode in Evaluate.")
            HStack {
                button("Previous", enabled: !s.running) { try s.loadDemo(s.demo - 1) }
                button("Next", enabled: !s.running) { try s.loadDemo(s.demo + 1) }
            }
            button("Load example \(s.demo + 1) of \(s.config.demos.count)", active: true, enabled: !s.running) {
                try s.loadDemo(s.demo)
            }
        case "Train":
            caption("Local training")
            Text("XY transfer").font(.title.bold())
            Text("Learn where to grasp and where to release from paired SO-101 trajectories.")
            Divider()
            row("Scripted layouts", "\(s.config.demos.count)")
            row("Input", "Cube + bowl XY")
            row("Fit", "Cubic regression")
            row("Compute", "MLX · GPU")
            button(s.trained ? "Train again" : "Train XY model", active: true, enabled: !s.running) { try s.train() }
            button("Train wrist vision", enabled: !s.running) { try s.calibrate(timed: true) }
            Text("Vision estimates cube XY from the first wrist image. Bowl XY is supplied.").font(.caption)
        default:
            caption("Episode")
            row("Cube XY", "\(s.mm[0]), \(s.mm[1]) mm")
            row("Bowl XY", "\(s.mm[2]), \(s.mm[3]) mm")
            row("Controller", s.model == "Demo" ? "Script \(s.demo + 1)" : "MLX · " + s.model)
            Divider()
            if let r = s.result {
                Text(r.success == true ? "Transfer passed" : "Transfer failed")
                    .font(.title.bold()).foregroundStyle(r.success == true ? mint : Color.orange)
                row("Peak lift", String(format: "%.1f mm", r.peak_mm ?? 0))
                row("Grasp", "\(r.bilateral_frames ?? 0) frames")
                row("Released above bowl", r.above_bowl_at_release == true ? "Yes" : "No")
                row("Settled", r.settled == true ? "Yes" : "No")
                if let path = s.saved {
                    button("Show dataset in Finder") { NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)]) }
                } else {
                    button("Save LeRobot v3 episode", active: true) { try s.save() }
                }
            } else {
                Text(s.running ? "Checking grasp, release and settling…" : "Choose a controller and press Play to measure a transfer.")
            }
        }
    }

    var body: some View {
        VStack(spacing: 18) {
            #if !NATIVE
            HStack(spacing: 8) {
                Image(systemName: "cube.transparent.fill").font(.title).foregroundStyle(mint)
                Text("Cubix").font(.title.bold())
                Text("Studio").font(.title).foregroundStyle(.secondary)
                Spacer()
                ForEach(s.modes, id: \.self) { tab in
                    button(tab, active: tab == s.mode) { s.mode = tab }
                }
            }
            #endif
            HStack(spacing: 16) {
                VStack(spacing: 12) {
                    HStack {
                        caption("SO-101   /   Pick and place")
                        if s.config.movie == nil {
                            Toggle("Record RGB", isOn: $s.recordVideo).disabled(s.running)
                        }
                        Spacer()
                        button("Scene", active: !s.wrist) { s.wrist = false; s.stage.resetCamera(); try s.render() }
                        button("Wrist", active: s.wrist) { s.wrist = true; try s.render() }
                    }
                    if s.config.movie == nil {
                        ViewerCanvas(stage: s.stage).id(ObjectIdentifier(s.stage))
                            .clipShape(RoundedRectangle(cornerRadius: 10))
                    } else if let image = s.picture {
                        Image(decorative: image, scale: 1).resizable().scaledToFit()
                            .frame(maxWidth: .infinity, maxHeight: .infinity)
                            .background(ink).clipShape(RoundedRectangle(cornerRadius: 10))
                    }
                    HStack {
                        Text(s.message).lineLimit(2)
                        Spacer()
                        Text(String(format: "%.2f s", Double(s.frame) / Double(s.config.fps))).monospacedDigit()
                    }
                    GeometryReader { g in
                        Capsule().fill(.white.opacity(0.12))
                        Capsule().fill(mint).frame(width: g.size.width * CGFloat(s.frame) / CGFloat(max(1, s.total)))
                    }.frame(height: 4)
                }.padding(16).background(panel, in: RoundedRectangle(cornerRadius: 16))
                VStack(alignment: .leading, spacing: 16) {
                    inspector
                    Spacer(minLength: 0)
                }.frame(width: 282).padding(22).background(panel, in: RoundedRectangle(cornerRadius: 16))
            }
            HStack {
                caption("Controller")
                button("Script \(s.demo + 1)", active: s.model == "Demo", enabled: !s.running) { try s.select("Demo") }
                button("MLX · XY", active: s.model == "XY", enabled: !s.running) {
                    try s.select("XY")
                }
                Spacer()
                button("Vision", active: s.model == "Vision", enabled: !s.running) {
                    if s.calibrated { try s.select("Vision") } else { s.mode = "Train" }
                }
                button("Track XY", active: s.model == "Track", enabled: !s.running) { try s.select("Track") }
                button("Reset") { try s.reset() }
                button(s.running ? "Stop" : "▶  Play", active: true) {
                    if s.running { s.stop(); s.message = "Stopped" } else { try s.reset(play: true) }
                }
            }
        }.font(.system(size: 15)).foregroundStyle(.white).padding(22)
            .frame(minWidth: 960, minHeight: 565).disabled(s.fitting).background(ink).environment(\.colorScheme, .dark)
    }
}

extension Studio {
    func loadDemo(_ index: Int) throws {
        demo = (index + config.demos.count) % config.demos.count
        model = "Demo"
        mm = config.demos[demo]
        try reset()
    }

    // Drive the same controls and render only our view, without recording the desktop.
    func movie(to directory: URL) throws {
        var number = 0
        func shot(_ count: Int = 1) throws {
            try autoreleasepool {
                let renderer = ImageRenderer(content: StudioView(s: self).frame(width: 1280, height: 800))
                guard let cg = renderer.cgImage,
                      let data = NSBitmapImageRep(cgImage: cg).representation(using: .png, properties: [:])
                else { throw ViewerError.rendering("Cannot render Studio") }
                let first = directory.appendingPathComponent(String(format: "%04d.png", number))
                try data.write(to: first)
                number += 1
                for _ in 1..<count {
                    try FileManager.default.linkItem(at: first, to: directory.appendingPathComponent(String(format: "%04d.png", number)))
                    number += 1
                }
            }
        }
        // 30 fps. During a drag only the numeric controls update until release.
        func drag(to point: [Int]) throws {
            let start = mm
            for i in 1...18 {
                let fraction = (1 - cos(Double(i) * .pi / 18)) / 2
                mm = zip(start, point).map { $0 + Int((Double($1 - $0) * fraction).rounded()) }
                message = "Release to update the scene"
                try shot()
            }
            try reset()
            try shot(20)
        }
        mode = "Train"
        try shot(45)
        try train()
        try shot(48)
        mode = "Build"
        try select("Demo")
        try shot(18)
        try drag(to: [201, -74, mm[2], mm[3]])
        try drag(to: [201, -74, 229, 94])
        try select("XY")
        try shot(27)
        mode = "Evaluate"
        try shot(27)
        try reset(play: true)
        while running {
            try autoreleasepool {
                wrist = (82..<144).contains(frame)
                try advance()
                try shot()
            }
        }
        guard result?.success == true else { throw ViewerError.simulation("Transfer failed") }
        try shot(54)
        try save()
        try shot(39)
    }
}
