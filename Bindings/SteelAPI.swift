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

@_cdecl("cubix_abi_version")
public func abiVersion() -> Int32 {
    2
}

@_cdecl("cubix_info")
public func environmentInfo(
    _ handle: UnsafeMutableRawPointer,
    _ outWorlds: UnsafeMutablePointer<Int32>,
    _ outJoints: UnsafeMutablePointer<Int32>
) -> Int32 {
    let env = Unmanaged<SteelEnvironment>.fromOpaque(handle).takeUnretainedValue()
    outWorlds.pointee = Int32(env.session.worlds)
    outJoints.pointee = Int32(env.driver.dofs.count)
    return 0
}

@_cdecl("cubix_joint_limits")
public func jointLimits(
    _ handle: UnsafeMutableRawPointer,
    _ outLow: UnsafeMutablePointer<Float>,
    _ outHigh: UnsafeMutablePointer<Float>,
    _ count: Int32
) -> Int32 {
    let env = Unmanaged<SteelEnvironment>.fromOpaque(handle).takeUnretainedValue()
    guard Int(count) == env.limits.count else { return 1 }
    for (i, range) in env.limits.enumerated() {
        outLow.advanced(by: i).pointee = range.lowerBound
        outHigh.advanced(by: i).pointee = range.upperBound
    }
    return 0
}

@_cdecl("cubix_body_poses")
public func bodyPoses(
    _ handle: UnsafeMutableRawPointer,
    _ names: UnsafePointer<CChar>,
    _ outPoses: UnsafeMutablePointer<Float>,
    _ count: Int32
) -> Int32 {
    let env = Unmanaged<SteelEnvironment>.fromOpaque(handle).takeUnretainedValue()
    let list = String(cString: names).components(separatedBy: "\n").filter { !$0.isEmpty }
    let expected = env.session.worlds * list.count * 7
    guard !list.isEmpty, Int(count) == expected else { return 1 }
    do {
        let poses = try env.bodyPoses(named: list)
        var offset = 0
        for world in poses {
            for body in world {
                outPoses.advanced(by: offset).update(from: body, count: 7)
                offset += 7
            }
        }
        return 0
    } catch {
        return 2
    }
}
