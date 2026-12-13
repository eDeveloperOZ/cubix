import Foundation

// Borrow input/output for the duration of one call. One owner closes each handle.
@_cdecl("cubix_create")
public func create(
    _ folder: UnsafePointer<CChar>, _ names: UnsafePointer<CChar>,
    _ count: Int32
) -> UnsafeMutableRawPointer? {
    do {
        let scene = URL(fileURLWithPath: String(cString: folder))
        let joints = String(cString: names).components(separatedBy: "\n")
        let env = try SteelEnvironment(scene: scene, joints: joints, worlds: Int(count))
        return Unmanaged.passRetained(env).toOpaque()
    } catch {
        FileHandle.standardError.write(Data("Cubix: \(error)\n".utf8))
        return nil
    }
}

@_cdecl("cubix_step")
public func step(
    _ handle: UnsafeMutableRawPointer, _ action: UnsafePointer<Float>?,
    _ output: UnsafeMutablePointer<Float>, _ size: Int32
) -> Int32 {
    let env = Unmanaged<SteelEnvironment>.fromOpaque(handle).takeUnretainedValue()
    let width = env.driver.dofs.count
    guard size == width * env.session.worlds else { return 1 }
    do {
        let rows: Batch
        if let action {
            rows = try env.step(
                (0..<env.session.worlds).map {
                    Array(UnsafeBufferPointer(start: action.advanced(by: $0 * width), count: width))
                })
        } else {
            rows = try env.reset()
        }
        for (i, row) in rows.enumerated() { output.advanced(by: i * width).update(from: row, count: width) }
        return 0
    } catch { return 2 }
}

@_cdecl("cubix_close")
public func closeEnvironment(_ handle: UnsafeMutableRawPointer) {
    Unmanaged<SteelEnvironment>.fromOpaque(handle).release()
}
