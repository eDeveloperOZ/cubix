import AVFoundation
import Foundation

// A bounded queue owns frame snapshots. Encoding never advances simulation.
final class Recording {
    let url: URL
    private let writer: AVAssetWriter
    private let input: AVAssetWriterInput
    private let adaptor: AVAssetWriterInputPixelBufferAdaptor
    private let queue = DispatchQueue(label: "Cubix.recording")
    private let slots = DispatchSemaphore(value: 8)
    private let fps: Int32
    private var error: Error?
    private let group = DispatchGroup()

    init(url: URL, fps: Int) throws {
        self.url = url
        self.fps = Int32(fps)
        writer = try AVAssetWriter(outputURL: url, fileType: .mp4)
        input = AVAssetWriterInput(
            mediaType: .video,
            outputSettings: [
                AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: 640, AVVideoHeightKey: 360,
                AVVideoCompressionPropertiesKey: [
                    AVVideoAverageBitRateKey: 4_000_000, AVVideoAllowFrameReorderingKey: false,
                ],
            ])
        adaptor = AVAssetWriterInputPixelBufferAdaptor(
            assetWriterInput: input,
            sourcePixelBufferAttributes: [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                kCVPixelBufferWidthKey as String: 640, kCVPixelBufferHeightKey as String: 360,
            ])
        writer.add(input)
        guard writer.startWriting() else { throw RuntimeError.invalid("video encoder unavailable") }
        writer.startSession(atSourceTime: .zero)
    }

    func append(_ pixels: [UInt8], step: Int) throws {
        guard pixels.count == 640 * 360 * 4, slots.wait(timeout: .now()) == .success else {
            throw RuntimeError.invalid("video encoder cannot keep up")
        }
        queue.async(group: group) { [self] in
            defer { slots.signal() }
            guard error == nil else { return }
            do {
                let deadline = ProcessInfo.processInfo.systemUptime + 3
                while !input.isReadyForMoreMediaData {
                    guard writer.status == .writing, ProcessInfo.processInfo.systemUptime < deadline else {
                        throw RuntimeError.invalid("video encoder stalled")
                    }
                    Thread.sleep(forTimeInterval: 0.002)
                }
                var buffer: CVPixelBuffer?
                guard let pool = adaptor.pixelBufferPool,
                    CVPixelBufferPoolCreatePixelBuffer(nil, pool, &buffer) == kCVReturnSuccess,
                    let buffer, CVPixelBufferLockBaseAddress(buffer, []) == kCVReturnSuccess
                else {
                    throw RuntimeError.invalid("video buffer allocation")
                }
                pixels.withUnsafeBytes { bytes in
                    let dest = CVPixelBufferGetBaseAddress(buffer)!
                    for y in 0..<360 {
                        dest.advanced(by: y * CVPixelBufferGetBytesPerRow(buffer)).copyMemory(
                            from: bytes.baseAddress!.advanced(by: y * 2560), byteCount: 2560)
                    }
                }
                CVPixelBufferUnlockBaseAddress(buffer, [])
                guard adaptor.append(buffer, withPresentationTime: CMTime(value: Int64(step), timescale: fps))
                else {
                    throw RuntimeError.invalid("video frame rejected")
                }
            } catch { self.error = error }
        }
    }

    func finish() throws {
        group.wait()
        if let error { throw error }
        input.markAsFinished()
        let done = DispatchSemaphore(value: 0)
        writer.finishWriting { done.signal() }
        guard done.wait(timeout: .now() + 20) == .success, writer.status == .completed else {
            throw RuntimeError.invalid("video finalization failed")
        }
    }

    deinit {
        if writer.status == .writing { writer.cancelWriting() }
    }
}
