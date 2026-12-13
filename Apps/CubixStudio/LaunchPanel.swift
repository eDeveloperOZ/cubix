import AppKit
import QuartzCore
import SwiftUI

// Coordinates and easing from the approved 1920 × 1080 motion study.
enum LaunchMotion {
    case first, quick

    var duration: Double { self == .first ? 4.8 : 1.05 }

    static func choose(first: Bool, reduce: Bool, check: Bool) -> Self? {
        if check || reduce { return nil }
        return first ? .first : .quick
    }

    struct Frame {
        var point: CGPoint
        var opacity, scale: Double
        var label = 0.0
        var baseline = 0.0
    }

    static func rise(_ t: Double, _ a: Double, _ b: Double) -> Double {
        let x = min(1, max(0, (t - a) / (b - a)))
        return x * x * x * (10 + x * (-15 + 6 * x))
    }

    func piece(_ index: Int, _ t: Double) -> Frame {
        let i = Double(index)
        let x = 978 + [-174.0, 126, -74, 126, -74][index] * 0.74
        let y = 455 + [0.0, -173.205, -173.205, 173.205, 173.205][index] * 0.74
        if self == .quick {
            let u = t - 0.042 * i
            let f = Self.rise(u, 0, 0.55)
            return Frame(
                point: CGPoint(x: x + (x - 978) * 0.46 * (1 - f), y: y + (y - 455) * 0.46 * (1 - f)),
                opacity: Self.rise(u, 0, 0.31), scale: 0.74 * (0.73 + 0.27 * f))
        }
        func r(_ a: Double, _ b: Double) -> Double { Self.rise(t, a, b) }
        let start = 0.10 * i
        let enter = r(start, start + 0.58)
        let from = 380 + 290 * i
        let times = [(2.32, 3.60), (2.20, 2.99), (2.52, 2.85), (2.38, 3.21), (2.25, 3.19)][index]
        var py = 480 + 62 * (1 - enter)
        switch index {
        case 0: py += (y - 480) * r(2, 3)
        case 1: py += -219 * r(1.84, 2.47) + (y - 261) * r(2.76, 3.22)
        case 2: py += (y - 480) * r(2.61, 3.25)
        case 3: py += (y - 480) * r(2.86, 3.47)
        default: py += 235 * r(1.99, 2.56) + (y - 715) * r(2.98, 3.58)
        }
        let p = CGPoint(x: from + (x - from) * r(times.0, times.1), y: py)
        return Frame(
            point: p, opacity: r(start, start + 0.32), scale: (0.78 + 0.22 * enter) * (0.82 - 0.08 * r(2, 3.1)),
            label: r(start + 0.15, start + 0.48) * (1 - r(1.68 + i * 0.042, 1.99 + i * 0.042)),
            baseline: 640 + 16 * (1 - r(start + 0.15, start + 0.53)) - 8 * r(1.7, 2.1))
    }
}

@MainActor
final class LaunchPanel: NSPanel {
    private let motion: LaunchMotion
    private let began = CACurrentMediaTime()
    private var keyMonitor: Any?
    private static let key = "CubixWorkspaceIntroSeen"

    static func start() -> LaunchPanel? {
        let env = ProcessInfo.processInfo.environment
        let check =
            env.keys.contains {
                $0.hasSuffix("_CHECK") || $0 == "CUBIX_QUIT_AFTER" || $0 == "CUBIX_TOUR_DIR" || $0 == "CUBIX_HEADLESS"
            }
            || CommandLine.arguments.contains("--pick")
        guard !check else { return nil }
        let first = !UserDefaults.standard.bool(forKey: key)
        let reduce = NSWorkspace.shared.accessibilityDisplayShouldReduceMotion
        guard let motion = LaunchMotion.choose(first: first, reduce: reduce, check: check) else { return nil }
        NSApp.setActivationPolicy(.regular)
        return LaunchPanel(motion)
    }

    init(_ motion: LaunchMotion) {
        self.motion = motion
        super.init(
            contentRect: NSRect(x: 0, y: 0, width: 800, height: 450), styleMask: .borderless, backing: .buffered,
            defer: false)
        isReleasedWhenClosed = false
        isOpaque = false
        backgroundColor = .clear
        level = .floating
        let view = NSView(frame: NSRect(x: 0, y: 0, width: 800, height: 450))
        contentView = view
        let root = CAGradientLayer()
        root.frame = view.bounds
        root.colors = [0x21252e, 0x14171e, 0x0f1117].map(Self.color)
        root.type = .radial
        root.locations = [0, 0.7, 1]
        root.startPoint = CGPoint(x: 0.5, y: 0.56)
        root.endPoint = CGPoint(x: 1.18, y: 1.24)
        root.cornerRadius = 18
        root.masksToBounds = true
        view.layer = root
        view.wantsLayer = true
        let design = CALayer()
        design.bounds = CGRect(x: 0, y: 0, width: 1920, height: 1080)
        design.position = CGPoint(x: 400, y: 225)
        design.setAffineTransform(CGAffineTransform(scaleX: 800.0 / 1920, y: 800.0 / 1920))
        root.addSublayer(design)
        let times = (0...Int(motion.duration * 60)).map { Double($0) / 60 }
        for (index, mode) in StudioMode.allCases.enumerated() {
            let samples = times.map { motion.piece(index, $0) }
            let cube = Self.cube(index)
            design.addSublayer(cube)
            animate(cube, "position", samples.map { NSValue(point: CGPoint(x: $0.point.x, y: 1080 - $0.point.y)) })
            animate(cube, "opacity", samples.map(\.opacity))
            animate(cube, "transform.scale", samples.map(\.scale))
            if motion == .first {
                let label = Self.text(mode.rawValue, size: 38, color: NSColor(mode.tint))
                design.addSublayer(label)
                animate(
                    label, "position",
                    samples.map { NSValue(point: CGPoint(x: 380 + 290 * Double(index), y: 1080 - $0.baseline + 12)) })
                animate(label, "opacity", samples.map(\.label))
            }
        }
        let title = Self.text("Cubix Studio", size: 82, color: .white)
        let fade = times.map {
            motion == .first ? LaunchMotion.rise($0, 3.44, 4.03) : LaunchMotion.rise($0, 0.35, 0.78)
        }
        design.addSublayer(title)
        animate(title, "position", fade.map { NSValue(point: CGPoint(x: 960, y: 1080 - 790 - 22 * (1 - $0) + 26)) })
        animate(title, "opacity", fade)
        if motion == .first {
            let skip = NSButton(title: "Skip  ⎋", target: self, action: #selector(finish))
            skip.frame = NSRect(x: 700, y: 18, width: 80, height: 30)
            skip.bezelStyle = .rounded
            skip.appearance = NSAppearance(named: .darkAqua)
            view.addSubview(skip)
            keyMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
                if event.keyCode == 53 || event.keyCode == 49 {
                    self?.finish()
                    return nil
                }
                return event
            }
        }
        // The render server continues animating while the main thread loads Steel.
        animate(root, "opacity", times.map { 1 - LaunchMotion.rise($0, motion.duration - 0.09, motion.duration) })
        center()
        orderFrontRegardless()
        CATransaction.flush()
        DispatchQueue.main.asyncAfter(deadline: .now() + max(0, motion.duration - (CACurrentMediaTime() - began))) {
            [weak self] in self?.finish()
        }
    }

    func ready() {
        if motion == .quick { finish() } else { UserDefaults.standard.set(true, forKey: Self.key) }
    }
    @objc func finish() {
        if let keyMonitor {
            NSEvent.removeMonitor(keyMonitor)
            self.keyMonitor = nil
        }
        orderOut(nil)
    }

    private func animate(_ layer: CALayer, _ key: String, _ values: [Any]) {
        let track = CAKeyframeAnimation(keyPath: key)
        track.duration = motion.duration
        track.values = values
        track.fillMode = .both
        track.isRemovedOnCompletion = false
        layer.add(track, forKey: key)
    }
    private static func text(_ value: String, size: CGFloat, color: NSColor) -> CATextLayer {
        let layer = CATextLayer()
        layer.bounds = CGRect(x: 0, y: 0, width: 800, height: size * 1.3)
        layer.string = NSAttributedString(
            string: value,
            attributes: [
                .foregroundColor: color,
                .font: NSFont.systemFont(ofSize: size, weight: size > 40 ? .semibold : .medium),
                .kern: size > 40 ? -3.0 : -0.65,
            ])
        layer.alignmentMode = .center
        layer.contentsScale = 2
        return layer
    }
    private static func color(_ hex: Int) -> CGColor { NSColor(Color(cubix: hex)).cgColor }
    private static func cube(_ i: Int) -> CALayer {
        let cube = CALayer()
        cube.bounds = CGRect(x: -110, y: -110, width: 220, height: 220)
        let edges = [
            CGPoint(x: 0, y: 106), CGPoint(x: 91.799, y: 53), CGPoint(x: 91.799, y: -53),
            CGPoint(x: 0, y: -106), CGPoint(x: -91.799, y: -53), CGPoint(x: -91.799, y: 53),
        ]
        let path = CGMutablePath()
        for j in 0..<6 {
            let p = edges[j]
            func near(_ q: CGPoint) -> CGPoint { CGPoint(x: p.x + 0.11 * (q.x - p.x), y: p.y + 0.11 * (q.y - p.y)) }
            let a = near(edges[(j + 5) % 6])
            if j == 0 { path.move(to: a) } else { path.addLine(to: a) }
            path.addQuadCurve(to: near(edges[(j + 1) % 6]), control: p)
        }
        path.closeSubpath()
        let mask = CAShapeLayer()
        mask.bounds = cube.bounds
        mask.path = path
        cube.mask = mask
        cube.backgroundColor = NSColor(StudioMode.allCases[i].tint).cgColor
        for side in [false, true] {
            let x: CGFloat = side ? 100 : -100
            let face = CAShapeLayer()
            let polygon = CGMutablePath()
            polygon.addLines(between: [.zero, CGPoint(x: x, y: 57.735), CGPoint(x: x, y: -110), CGPoint(x: 0, y: -110)])
            polygon.closeSubpath()
            face.path = polygon
            face.fillColor = color(
                (side
                    ? [0x2a65c5, 0xdc4b16, 0xcb304f, 0xde900d, 0x189d61]
                    : [0x538ff0, 0xfa792d, 0xff586b, 0xffc32d, 0x39cb78])[i])
            cube.addSublayer(face)
        }
        let light = CAGradientLayer()
        light.frame = cube.bounds
        light.colors = [
            NSColor.white.withAlphaComponent(0.16).cgColor, NSColor.clear.cgColor,
            NSColor.black.withAlphaComponent(0.06).cgColor,
        ]
        light.startPoint = CGPoint(x: 0, y: 1)
        light.endPoint = CGPoint(x: 0.25, y: 0)
        cube.addSublayer(light)
        let seams = CAShapeLayer()
        let line = CGMutablePath()
        line.addLines(between: [edges[5], .zero, edges[1]])
        line.move(to: .zero)
        line.addLine(to: edges[3])
        seams.path = line
        seams.fillColor = nil
        seams.strokeColor = NSColor.white.withAlphaComponent(0.19).cgColor
        seams.lineWidth = 1.65
        cube.addSublayer(seams)
        return cube
    }
}
