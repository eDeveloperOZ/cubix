import SteelViewer
import SteelViewerRender
import SwiftUI

@MainActor
struct TrainingFeedback: View {
    @ObservedObject var w: World
    @ViewState private var result: Result<TrajectoryRound?, Error>?

    // Read once when the experiment becomes idle, including after a reopen.
    private var source: URL? { w.running || w.busy ? nil : w.experiment?.run }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            if source != nil, let result {
                switch result {
                case .success(.some(let round)):
                    Text("Last saved search round").font(.headline)
                    Text("\(round.passed)/\(round.worlds) worlds succeeded")
                        .font(.body.bold()).foregroundStyle(round.passed == 0 ? Color.orange : Color.green)
                    if let goals = w.task.objects, goals.count == round.motion.count {
                        ForEach(round.motion.indices, id: \.self) { i in
                            let motion = round.motion[i]
                            let name = w.scene.entity(goals[i].id)?.name ?? "Target \(i+1)"
                            VStack(alignment: .leading, spacing: 2) {
                                Text(name).bold()
                                Text("Moved ≥1 mm in \(motion.displaced)/\(round.worlds) worlds")
                                Text("Peak shift from start · \(motion.peakMM, specifier: "%.2f") mm")
                                if goals[i].matchRotation || motion.angleChanged > 0 {
                                    Text("Angle error changed ≥1° in \(motion.angleChanged)/\(round.worlds) worlds")
                                }
                            }
                        }
                    }
                    Text(round.guidance)
                case .success(.none):
                    Text("No saved search round for this task. A successful demonstration can seed the search.")
                case .failure:
                    Text("Couldn’t verify the last search round for this task. Results unavailable.")
                }
            }
            Text("Trajectory saves the highest-scoring commands across rounds, even if no world succeeds.")
                .foregroundStyle(.secondary)
        }
        .font(.caption)
        .fixedSize(horizontal: false, vertical: true)
        .onChange(of: source, initial: true) { _, url in
            result = nil
            if url != nil, let experiment = w.experiment {
                result = Result { try experiment.lastTrajectoryRound() }
            }
        }
    }
}
