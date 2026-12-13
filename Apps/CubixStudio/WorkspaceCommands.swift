import AppKit

extension Workspace: NSMenuItemValidation {
    private var canEdit: Bool {
        !loading && !world.running && !example && editor.preview == nil
    }

    func installMenus(_ window: NSWindow) {
        guard let main = NSApp.mainMenu else { return }
        let file = NSMenu(title: "File")
        main.insertItem(withTitle: "", action: nil, keyEquivalent: "", at: 1).submenu = file
        func item(_ title: String, _ key: String, _ action: Selector) -> NSMenuItem {
            let entry = file.addItem(withTitle: title, action: action, keyEquivalent: key)
            entry.target = self
            return entry
        }
        _ = item("New Project", "n", #selector(newDocument))
        _ = item("Open Project or Scene…", "o", #selector(openDocument))
        file.addItem(.separator())
        _ = item("Save Project", "s", #selector(saveDocument))
        item("Save Project As…", "s", #selector(saveCopy)).keyEquivalentModifierMask = [.shift, .command]
        file.addItem(.separator())
        file.addItem(withTitle: "Close", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w").target =
            window
        let modes = NSMenu(title: "Workspace")
        main.addItem(withTitle: "", action: nil, keyEquivalent: "").submenu = modes
        for (i, mode) in StudioMode.allCases.enumerated() {
            let entry = modes.addItem(
                withTitle: mode.rawValue, action: #selector(selectMode(_:)), keyEquivalent: String(i + 1))
            entry.target = self
        }
    }

    func validateMenuItem(_ menuItem: NSMenuItem) -> Bool {
        if menuItem.action == #selector(selectMode(_:)) {
            return !example && !world.running && !loading && original == nil
        }
        if menuItem.action == #selector(saveCopy) { return canEdit && !testingCurrentLayout }
        return canEdit && (menuItem.action != #selector(saveDocument) || original == nil)
    }

    @objc private func newDocument() { newProject() }
    @objc private func openDocument() { open() }
    @objc private func saveDocument() { save() }
    @objc private func saveCopy() { save(asCopy: true) }
    @objc private func selectMode(_ sender: NSMenuItem) { navigate(sender.title) }
}
