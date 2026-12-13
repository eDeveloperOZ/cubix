import CubixRuntime

struct Hold: JointController {
    func commands(_ positions: Batch, goals: Batch) -> Batch { positions }
}
let hold = Hold().commands([[0],[1]], goals: [[1],[1]])
let task = Objective.joints(goals: [[1],[1]], tolerance: 0.05)
let results = try task.score([hold, hold, [[1],[1]]], hold: 2)
precondition(!results[0].success && results[0].reward == -0.5 && results[1].success)
let goal = PoseTolerance(mm: 10, degrees: 5)
let pose = Objective.poses([goal,goal])
let close: [Float] = [0,0,0,10,5,0], miss: [Float] = [0,0,0,10,5.01,0]
let scores = try pose.score([[miss+miss,miss+miss],[close+miss,miss+close],[close+close,close+close]], hold: 1)
precondition(scores[0].success && !scores[1].success)
var camera = RGBGrid()
var pixels = [UInt8](repeating: 0, count: 360*2600)
pixels[2] = 255
pixels[pixels.count-44] = 255
let image = try camera.observe(bgra: pixels, stride: 2600)
precondition(image.first == 0.0025 && image.last == 0.0025 && image[1] == 0)
print("Controller, hold, ordered arrivals and padded BGRA passed")
