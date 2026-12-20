import Assets
import Foundation
import Scene
import Solver
import SteelViewer

final class JointDriver: Controller {
    let dofs, coords: [Int]
    var targets: Batch = []

    init(_ dofs: [Int], _ compiled: CompiledScene) throws {
        let model = compiled.model
        guard !dofs.isEmpty, Set(dofs).count == dofs.count else { throw RuntimeError.invalid("joint list") }
        self.dofs = dofs
        coords = try dofs.map { dof in
            guard
                let j = model.jointQdStart.indices.first(where: {
                    $0 + 1 < model.jointQdStart.count && Int(model.jointQdStart[$0]) == dof
                        && Int(model.jointQdStart[$0 + 1]) == dof + 1
                })
            else { throw RuntimeError.invalid("scalar joint expected") }
            return Int(model.jointQStart[j])
        }
    }

    func prepare(for layout: ControlLayout) throws {
        try layout.validate(dofs: dofs, for: "Cubix worlds")
        guard coords.allSatisfy({ $0 < layout.coordinatesPerWorld }) else {
            throw RuntimeError.invalid("coordinate")
        }
    }

    func control(_ time: ControlTime, state: ControlState, commands: ControlCommands) {
        for (world, row) in targets.enumerated() {
            for i in dofs.indices { commands.setTargetPosition(row[i], world: world, dof: dofs[i]) }
        }
    }

    func observe(_ session: SimulationSession) -> Batch {
        let q = session.state.q
        let stride = q.count / session.worlds
        return (0..<session.worlds).map { w in coords.map { q[w * stride + $0] } }
    }
}

// Confine one session to a single serial caller. Steel publishes host state after step.
final class SteelEnvironment {
    let driver: JointDriver
    let session: SimulationSession
    let limits: [ClosedRange<Float>]

    convenience init(scene: URL, joints: [String], worlds: Int) throws {
        guard (1...64).contains(worlds) else { throw RuntimeError.invalid("world count") }
        let source = try SteelInput.load(from: scene)
        let (description, _) = try NewtonSceneConversion.description(of: source, lenient: false)
        try self.init(description: description, joints: joints, worlds: worlds)
    }

    init(description: SceneDescription, joints: [String], worlds: Int,
         configure: (inout SimulationContent, CompiledScene) throws -> Void = { _, _ in }) throws {
        guard (1...64).contains(worlds) else { throw RuntimeError.invalid("world count") }
        var ranges = [ClosedRange<Float>]()
        var compiled: CompiledScene?
        var content = try SimulationContent.description(description, worlds: worlds) { model in
            compiled = model
            let ids = try joints.map { name -> Int in
                guard let id = model.dof(ofJoint: name),
                    let joint = description.joints.first(where: { $0.name == name }),
                    let axis = joint.dofs.first, axis.drive != nil, axis.lower < axis.upper
                else { throw RuntimeError.invalid("unknown or passive joint " + name) }
                ranges.append(Float(axis.lower)...Float(axis.upper))
                return id
            }
            return try JointDriver(ids, model)
        }
        guard let compiled, let active = content.controller as? JointDriver else { throw RuntimeError.invalid("controller") }
        try configure(&content, compiled)
        driver = active
        limits = ranges
        session = try SimulationSession(content: content, backend: .metal)
    }

    func reset() throws -> Batch {
        driver.targets = []
        try session.reset()
        return driver.observe(session)
    }

    func validate(_ actions: Batch) throws {
        guard actions.count == session.worlds,
            actions.allSatisfy({ row in
                row.count == limits.count
                    && row.indices.allSatisfy { row[$0].isFinite && limits[$0].contains(row[$0]) }
            })
        else { throw RuntimeError.invalid("action shape or bounds") }
    }

    func step(_ actions: Batch) throws -> Batch {
        try validate(actions)
        driver.targets = actions
        try session.step()
        return driver.observe(session)
    }
}
