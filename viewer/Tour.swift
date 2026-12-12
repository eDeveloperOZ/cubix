import AppKit
import SwiftUI
import SteelViewer

// A walkthrough of real solver frames. No screen permissions or desktop capture.
@MainActor
final class Tour {
    private let folder: URL
    private var index = 0
    private var capture: HeadlessCapture?

    init(_ folder: URL) throws {
        self.folder = folder
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
    }

    func shot(_ stage: ViewerStage, _ title: String, _ note: String, hold: Int = 1) throws {
        try autoreleasepool {
            if capture?.stage !== stage {
                capture = HeadlessCapture(stage: stage, width: 1280, height: 720)
            }
            guard let capture else { throw ViewerError.rendering("Missing tour stage") }
            let photo = try capture.image()
            let view = ZStack {
                Image(decorative: photo, scale: 1)
                VStack {
                    HStack {
                        Image(systemName: "cube.transparent.fill").foregroundStyle(.mint)
                        Text("Cubix Studio").bold()
                        Spacer()
                        Text("APPLE SILICON   /   METAL + MLX").font(.system(size: 15, weight: .semibold)).tracking(2)
                    }.font(.system(size: 26)).padding(.horizontal, 36).frame(height: 66).background(Color.black.opacity(0.87))
                    Spacer()
                    HStack {
                        VStack(alignment: .leading, spacing: 5) {
                            Text(title).font(.system(size: 28, weight: .bold))
                            Text(note).font(.system(size: 20, weight: .medium)).foregroundStyle(.mint)
                        }
                        Spacer()
                    }.padding(.horizontal, 36).frame(height: 98).background(Color.black.opacity(0.9))
                }
            }.frame(width: 1280, height: 720).foregroundStyle(.white)
            guard let image = ImageRenderer(content: view).cgImage,
                  let png = NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:])
            else { throw ViewerError.rendering("Cannot write walkthrough") }
            func path(_ i: Int) -> URL { folder.appendingPathComponent(String(format: "%05d.png", i)) }
            let first = path(index)
            try png.write(to: first)
            index += 1
            for _ in 1..<hold {
                try FileManager.default.linkItem(at: first, to: path(index))
                index += 1
            }
        }
    }
}
