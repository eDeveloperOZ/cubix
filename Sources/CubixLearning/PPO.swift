import Foundation
import MLX

/// Multi-joint Actor-Critic network for PPO training and deterministic evaluation in MLX Swift.
struct PPONetwork {
    static let hidden = 64
    static let actorKeys = ["actor.0.weight", "actor.0.bias", "actor.1.weight", "actor.1.bias", "actor.log_std"]
    static let criticKeys = ["critic.0.weight", "critic.0.bias", "critic.1.weight", "critic.1.bias"]

    static func encode(q: MLXArray, goals: MLXArray, scale: Float) -> MLXArray {
        MLX.clip((goals - q) / scale, min: -4, max: 4)
    }

    static func actorMean(_ obs: MLXArray, params: [MLXArray]) -> MLXArray {
        let h = MLX.tanh(matmul(obs, params[0].T) + params[1])
        return MLX.tanh(matmul(h, params[2].T) + params[3])
    }

    static func criticValue(_ obs: MLXArray, params: [MLXArray]) -> MLXArray {
        let h = MLX.tanh(matmul(obs, params[0].T) + params[1])
        return (matmul(h, params[2].T) + params[3]).reshaped(-1)
    }
}

/// On-policy Proximal Policy Optimization (PPO) trainer with GAE across parallel Steel worlds.
final class PPOTrainer {
    private var actor = [MLXArray]()
    private var critic = [MLXArray]()
    private var actorM = [MLXArray]()
    private var actorV = [MLXArray]()
    private var criticM = [MLXArray]()
    private var criticV = [MLXArray]()

    private var obsBuffer = [Batch]()
    private var normActionBuffer = [Batch]()
    private var logProbBuffer = [[Float]]()
    private var valueBuffer = [[Float]]()
    private var joints = 0
    private var scale: Float = 0.05

    func start(joints: Int, round: Int, scale: Float = 0.05, seed: UInt64 = 42) throws {
        guard joints > 0, scale.isFinite, scale > 0 else { throw RuntimeError.invalid("PPO configuration") }
        self.joints = joints
        self.scale = scale
        obsBuffer.removeAll(keepingCapacity: true)
        normActionBuffer.removeAll(keepingCapacity: true)
        logProbBuffer.removeAll(keepingCapacity: true)
        valueBuffer.removeAll(keepingCapacity: true)

        if round == 1 || actor.isEmpty {
            MLXRandom.seed(seed)
            let h = PPONetwork.hidden
            func random(_ shape: [Int], fanIn: Int) -> MLXArray {
                let bound = 1 / Float(Swift.max(1, fanIn)).squareRoot()
                return MLXRandom.uniform(-bound..<bound, shape)
            }
            actor = [
                random([h, joints], fanIn: joints),
                MLXArray.zeros([h]),
                random([joints, h], fanIn: h) * 0.25,
                MLXArray.zeros([joints]),
                MLXArray([Float](repeating: -1.2, count: joints)),
            ]
            critic = [
                random([h, joints], fanIn: joints),
                MLXArray.zeros([h]),
                random([1, h], fanIn: h) * 0.25,
                MLXArray.zeros([1]),
            ]
            actorM = actor.map { MLXArray.zeros($0.shape) }
            actorV = actorM
            criticM = critic.map { MLXArray.zeros($0.shape) }
            criticV = criticM
            eval(actor + critic)
        }
    }

    func act(_ q: Batch, goals: Batch) throws -> Batch {
        guard !actor.isEmpty, q.count == goals.count, !q.isEmpty else {
            throw RuntimeError.invalid("PPO uninitialized or empty batch")
        }
        let qArr = MLXArray(q)
        let gArr = MLXArray(goals)
        let obs = PPONetwork.encode(q: qArr, goals: gArr, scale: scale)
        let mean = PPONetwork.actorMean(obs, params: actor)
        let logStd = MLX.clip(actor[4], min: -3.0, max: 0.5)
        let std = MLX.exp(logStd)
        let noise = MLXRandom.normal([q.count, joints])
        let sampled = MLX.clip(mean + noise * std.reshaped(1, joints), min: -1, max: 1)
        let diff = (sampled - mean) / std.reshaped(1, joints)
        let logProb = MLX.sum(-0.5 * MLX.square(diff) - logStd.reshaped(1, joints) - 0.9189385, axis: 1)
        let values = PPONetwork.criticValue(obs, params: critic)
        let targets = qArr + sampled * scale
        eval(obs, sampled, logProb, values, targets)

        obsBuffer.append(obs.rows(width: joints))
        normActionBuffer.append(sampled.rows(width: joints))
        logProbBuffer.append(logProb.asArray(Float.self))
        valueBuffer.append(values.asArray(Float.self))
        return targets.rows(width: joints)
    }

    /// Update actor and critic from one completed parallel rollout using GAE + clipped PPO objective.
    func update(
        stepRewards: [[Float]],
        gamma: Float = 0.99,
        lambda: Float = 0.95,
        clipEps: Float = 0.2,
        epochs: Int = 4,
        learningRate: Float = 0.003
    ) throws -> Weights {
        let horizon = obsBuffer.count
        guard horizon > 0, stepRewards.count == horizon, let worlds = obsBuffer.first?.count, worlds > 0 else {
            throw RuntimeError.invalid("PPO rollout buffer")
        }

        // Compute Generalized Advantage Estimation (GAE) per world.
        var advantages = Array(repeating: Array(repeating: Float(0), count: worlds), count: horizon)
        var returns = Array(repeating: Array(repeating: Float(0), count: worlds), count: horizon)
        for w in 0..<worlds {
            var gae: Float = 0
            var nextValue: Float = 0
            for t in stride(from: horizon - 1, through: 0, by: -1) {
                let r = stepRewards[t][w]
                let v = valueBuffer[t][w]
                let delta = r + gamma * nextValue - v
                gae = delta + gamma * lambda * gae
                advantages[t][w] = gae
                returns[t][w] = gae + v
                nextValue = v
            }
        }

        let flatObs = MLXArray(obsBuffer.flatMap { $0 })
        let flatAct = MLXArray(normActionBuffer.flatMap { $0 })
        let flatOldLogP = MLXArray(logProbBuffer.flatMap { $0 })
        let rawAdv = MLXArray(advantages.flatMap { $0 })
        let flatAdv = (rawAdv - MLX.mean(rawAdv)) / (MLX.std(rawAdv) + 1e-6)
        let flatRet = MLXArray(returns.flatMap { $0 })
        eval(flatObs, flatAct, flatOldLogP, flatAdv, flatRet)

        let actorCount = actor.count
        let actorGrad = valueAndGrad(
            { args in
                let params = Array(args.prefix(actorCount))
                let obs = args[actorCount]
                let act = args[actorCount + 1]
                let oldLP = args[actorCount + 2]
                let adv = args[actorCount + 3]
                let mean = PPONetwork.actorMean(obs, params: params)
                let logStd = MLX.clip(params[4], min: -3.0, max: 0.5)
                let std = MLX.exp(logStd)
                let diff = (act - mean) / std.reshaped(1, self.joints)
                let newLP = MLX.sum(-0.5 * MLX.square(diff) - logStd.reshaped(1, self.joints) - 0.9189385, axis: 1)
                let ratio = MLX.exp(MLX.clip(newLP - oldLP, min: -10, max: 10))
                let surr1 = ratio * adv
                let surr2 = MLX.clip(ratio, min: 1 - clipEps, max: 1 + clipEps) * adv
                let policyLoss = MLX.mean(MLX.maximum(-surr1, -surr2))
                let entropy = MLX.sum(logStd + 1.4189385, axis: 0)
                return [policyLoss - 0.01 * entropy]
            }, argumentNumbers: 0..<actorCount)

        let criticCount = critic.count
        let criticGrad = valueAndGrad(
            { args in
                let params = Array(args.prefix(criticCount))
                let pred = PPONetwork.criticValue(args[criticCount], params: params)
                let target = args[criticCount + 1]
                return [MLX.mean(MLX.square(pred - target))]
            }, argumentNumbers: 0..<criticCount)

        for _ in 0..<epochs {
            let (_, ag) = actorGrad(actor + [flatObs, flatAct, flatOldLogP, flatAdv])
            for i in actor.indices {
                actorM[i] = 0.9 * actorM[i] + 0.1 * ag[i]
                actorV[i] = 0.999 * actorV[i] + 0.001 * MLX.square(ag[i])
                actor[i] = actor[i] - learningRate * actorM[i] / (MLX.sqrt(actorV[i]) + 1e-8)
            }
            let (_, cg) = criticGrad(critic + [flatObs, flatRet])
            for i in critic.indices {
                criticM[i] = 0.9 * criticM[i] + 0.1 * cg[i]
                criticV[i] = 0.999 * criticV[i] + 0.001 * MLX.square(cg[i])
                critic[i] = critic[i] - learningRate * criticM[i] / (MLX.sqrt(criticV[i]) + 1e-8)
            }
            eval(actor + actorM + actorV + critic + criticM + criticV)
        }

        var out = Weights()
        for (k, v) in zip(PPONetwork.actorKeys, actor) { out[k] = v }
        for (k, v) in zip(PPONetwork.criticKeys, critic) { out[k] = v }
        out["scale"] = MLXArray([scale])
        return out
    }
}
