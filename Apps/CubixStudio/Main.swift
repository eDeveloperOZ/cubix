import AppKit
import Foundation
import SteelViewer

@main
enum CubixStudio {
    @MainActor static func main() {
        // A child exiting early must surface as a write error.
        signal(SIGPIPE, SIG_IGN)
        do {
            guard let resources = Bundle.main.resourceURL else {
                throw ViewerError.load("Missing Studio resources")
            }
            setenv("STEEL_METAL_RESOURCES", resources.path, 1)
            let fm = FileManager.default
            let tmp = fm.temporaryDirectory.appendingPathComponent("cubix-" + UUID().uuidString)
            try fm.createDirectory(at: tmp, withIntermediateDirectories: false)
            defer { try? fm.removeItem(at: tmp) }
            let data = resources.appendingPathComponent("tabletop")
            for file in ["assets", "base.xml", "bowl.xml"] {
                try fm.createSymbolicLink(
                    at: tmp.appendingPathComponent(file), withDestinationURL: data.appendingPathComponent(file))
            }
            let checkout = Bundle.main.bundleURL.deletingLastPathComponent().deletingLastPathComponent()
            let local = fm.fileExists(atPath: checkout.appendingPathComponent("cubix/studio.py").path)
            let support = try fm.url(
                for: .applicationSupportDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
            let base = local ? checkout : support.appendingPathComponent("Cubix")
            var run = base.appendingPathComponent("runs/studio")
            var args = CommandLine.arguments.dropFirst()
            if args.first == "--run" {
                args = args.dropFirst()
                guard let path = args.first else { throw ViewerError.load("Expected a run directory") }
                run = URL(fileURLWithPath: path)
                args = args.dropFirst()
            }
            if args.first == "--pick" {
                args = args.dropFirst()
                if args.first == "--wrist" { args = args.dropFirst() }
            }
            guard args.isEmpty else { throw ViewerError.load("Use Cubix Studio.command for legacy CLI options") }
            var config =
                try JSONSerialization.jsonObject(
                    with: Data(contentsOf: data.appendingPathComponent("studio.json"))) as! [String: Any]
            config["scene"] = data.appendingPathComponent("scene.xml").path
            config["projects"] = run.appendingPathComponent("projects").path
            config["trained"] = fm.fileExists(atPath: run.appendingPathComponent("xy.safetensors").path)
            config["calibrated"] = fm.fileExists(atPath: run.appendingPathComponent("vision.safetensors").path)
            try JSONSerialization.data(withJSONObject: config).write(to: tmp.appendingPathComponent("config.json"))
            try runStudio(folder: tmp, callback: { 1 })
        } catch {
            FileHandle.standardError.write(Data("Cubix Studio: \(error)\n".utf8))
            if !ProcessInfo.processInfo.environment.keys.contains(where: { $0.hasSuffix("_CHECK") }) {
                NSAlert(error: error).runModal()
            }
            exit(1)
        }
    }

    @MainActor static func menu(_ window: NSWindow) {
        let menu = NSMenu()
        let app = NSMenu()
        menu.addItem(withTitle: "", action: nil, keyEquivalent: "").submenu = app
        app.addItem(
            withTitle: "About Cubix Studio", action: #selector(Preferences.about),
            keyEquivalent: "").target = Preferences.shared
        app.addItem(withTitle: "Settings…", action: #selector(Preferences.show), keyEquivalent: ",").target =
            Preferences.shared
        app.addItem(.separator())
        app.addItem(
            withTitle: "Quit Cubix Studio", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "q"
        ).target = window
        let edit = NSMenu(title: "Edit")
        menu.addItem(withTitle: "", action: nil, keyEquivalent: "").submenu = edit
        for (name, key) in [("Cut", "x"), ("Copy", "c"), ("Paste", "v"), ("Select All", "a")] {
            edit.addItem(
                withTitle: name, action: NSSelectorFromString(key == "a" ? "selectAll:" : name.lowercased() + ":"),
                keyEquivalent: key)
        }
        NSApp.mainMenu = menu
        if !ProcessInfo.processInfo.environment.keys.contains(where: { $0.hasSuffix("_CHECK") || $0 == "CUBIX_QUIT_AFTER" }) {
            window.setFrameAutosaveName("Cubix Studio")
        }
    }
}

@MainActor private final class Preferences: NSObject {
    static let shared = Preferences()
    @objc func about() {
        let info = Bundle.main.infoDictionary ?? [:]
        NSApp.orderFrontStandardAboutPanel(options: [
            .applicationVersion: info["CubixRelease"] as? String ?? "",
            .version: info["CFBundleVersion"] as? String ?? "",
        ])
    }
    @objc func show() {
        let dialog = NSAlert()
        dialog.messageText = "Default parallel worlds"
        dialog.informativeText = "Applies when you next open Studio."
        let picker = NSPopUpButton(frame: NSRect(x: 0, y: 0, width: 150, height: 26))
        picker.addItems(withTitles: ["2", "4", "8", "16"])
        picker.selectItem(withTitle: String(World.defaultCount))
        dialog.accessoryView = picker
        dialog.addButton(withTitle: "Save")
        dialog.addButton(withTitle: "Cancel")
        if dialog.runModal() == .alertFirstButtonReturn {
            UserDefaults.standard.set(Int(picker.titleOfSelectedItem ?? "4"), forKey: "worlds")
        }
    }
}

extension World {
    static var defaultCount: Int {
        let n = UserDefaults.standard.integer(forKey: "worlds")
        return [2, 4, 8, 16].contains(n) ? n : 4
    }
}
