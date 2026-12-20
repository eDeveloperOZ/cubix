import AVKit
import SteelViewerRender
import SwiftUI

struct EpisodeBrowser: View {
    let root: URL
    let versions: [UUID]
    let current: URL?
    let count: Int
    @ViewState private var rows = [RecordedEpisode]()
    @ViewState private var selected: URL?
    @ViewState private var error = false
    @ViewState private var playing: RecordedEpisode?

    var body: some View {
        VStack(alignment: .leading, spacing: 9) {
            Divider()
            Text("Project recordings · \(rows.count)").font(.headline)
            if error {
                Text("Couldn’t read the project recordings. Check that the scene folders are accessible.")
            } else if rows.isEmpty {
                Text("No episodes yet. Select an RGB sensor in Task to include video, then record an episode.")
                    .foregroundStyle(Color.detail)
            } else if let row = rows.first(where: { $0.id == selected }) {
                Picker("Recording", selection: $selected) {
                    ForEach(rows) { entry in
                        Text(
                            "v\(entry.version) · \(entry.shortID) · \(entry.recorded.formatted(date: .omitted, time: .shortened))"
                        )
                        .tag(Optional(entry.id))
                    }
                }.labelsHidden().frame(maxWidth: .infinity)
                Text(row.recorded.formatted(date: .abbreviated, time: .omitted)).foregroundStyle(Color.detail)
                Text(row.instruction).lineLimit(3).help(row.instruction)
                Text(row.run.path == current?.path ? "Current task" : "Earlier task · Scene v\(row.version)")
                    .foregroundStyle(Color.detail)
                EpisodeSummary(row: row).id(row.id)
                Picker(
                    "Split",
                    selection: Binding(
                        get: { EpisodeCuration.split(for: row.id) },
                        set: { next in try? EpisodeCuration.set(next, for: row.id) })
                ) {
                    ForEach(EpisodeSplit.allCases, id: \.self) { split in
                        Text(split.label).tag(split)
                    }
                }.pickerStyle(.segmented)
                if row.movie != nil {
                    PlaybackButton("Watch recording") { playing = row }
                    Text("Plays saved video without running a controller.").foregroundStyle(Color.detail)
                } else {
                    Text(
                        "No video file for this episode. To record video, choose an RGB sensor in Task before recording."
                    )
                    .foregroundStyle(Color.detail)
                }
            }
        }.font(.caption).fixedSize(horizontal: false, vertical: true)
            .task(id: count) {
                do {
                    rows = try RecordedEpisode.list(root, versions: versions)
                    selected = (rows.first(where: { $0.run.path == current?.path }) ?? rows.first)?.id
                    error = false
                } catch { self.error = true }
            }
            .sheet(item: $playing) { item in
                if let url = item.movie {
                    RecordingPlayer(movie: url, title: "Recording · v\(item.version) · \(item.shortID)") {
                        playing = nil
                    }
                }
            }
    }
}

private struct EpisodeSummary: View {
    let row: RecordedEpisode
    @ViewState private var info: RecordedEpisode.Details?
    @ViewState private var unavailable = false
    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            if let info {
                LabeledContent("Sensor", value: row.sensor(info.camera))
                LabeledContent("Length", value: info.length)
                LabeledContent("Source", value: info.manual.map { $0 ? "Manual" : "Script" } ?? "Unknown")
                LabeledContent("Task result", value: info.passed.map { $0 ? "Passed" : "Missed" } ?? "Unknown")
            } else if unavailable {
                Text(
                    row.native
                        ? "Recording details unavailable." : "Legacy NPZ details require the local Python adapter.")
            } else {
                ProgressView().controlSize(.small)
            }
        }.task {
            do {
                if row.native {
                    info = try row.details()
                } else {
                    info = try await Task.detached { try row.details() }.value
                }
            } catch { unavailable = true }
        }
    }
}

private struct RecordingSurface: NSViewRepresentable {
    let player: AVPlayer?
    func makeNSView(context: Context) -> AVPlayerView {
        let view = AVPlayerView()
        view.controlsStyle = .inline
        view.showsFullScreenToggleButton = false
        return view
    }
    func updateNSView(_ view: AVPlayerView, context: Context) {
        view.player = player
    }
}

private struct RecordingPlayer: View {
    let movie: URL
    let title: String
    let close: () -> Void
    @ViewState private var player: AVPlayer?
    @ViewState private var failed = false

    var body: some View {
        VStack(spacing: 12) {
            HStack {
                Label(title, systemImage: "film").font(.headline)
                Spacer()
                Button("Done", action: close).keyboardShortcut(.cancelAction)
            }
            if failed {
                Text("This video couldn’t be opened. The episode data is still in the project.")
            } else {
                RecordingSurface(player: player).frame(width: 640, height: 360)
            }
        }
        .padding(16)
        .task {
            let asset = AVURLAsset(url: movie)
            guard (try? await asset.load(.isPlayable)) == true, !Task.isCancelled else {
                failed = true
                return
            }
            player = AVPlayer(playerItem: AVPlayerItem(asset: asset))
            player?.play()
        }
        .onDisappear {
            player?.pause()
            player = nil
        }
    }
}

// Use one native playback control for saved media and controller runs.
// The action is supplied by the caller, never inferred from a movie URL.
struct PlaybackButton: NSViewRepresentable {
    let title: String
    let action: () -> Void
    @Environment(\.isEnabled) private var enabled

    init(_ title: String, action: @escaping () -> Void) {
        self.title = title
        self.action = action
    }

    final class Target: NSObject {
        var invoke: (() -> Void)?
        @objc func play() { invoke?() }
    }

    func makeCoordinator() -> Target { Target() }

    func makeNSView(context: Context) -> NSButton {
        let button = NSButton(title: title, target: context.coordinator, action: #selector(Target.play))
        button.bezelStyle = .rounded
        button.controlSize = .large
        button.image = NSImage(systemSymbolName: "play.fill", accessibilityDescription: nil)
        button.imagePosition = .imageLeading
        button.setContentHuggingPriority(.required, for: .horizontal)
        return button
    }
    func updateNSView(_ button: NSButton, context: Context) {
        context.coordinator.invoke = action
        button.title = title
        button.isEnabled = enabled
    }
}
