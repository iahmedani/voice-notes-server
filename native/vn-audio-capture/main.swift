import Foundation
import ScreenCaptureKit
import CoreMedia

// Streams SYSTEM AUDIO ONLY as PCM float32 @ 16kHz to stdout.
// Mic is captured separately by Electron (which has mic permission).
// Usage: vn-audio-capture [--sample-rate 16000]
// Send SIGINT to stop.

let sampleRate: Int = {
    if let idx = CommandLine.arguments.firstIndex(of: "--sample-rate"),
       idx + 1 < CommandLine.arguments.count,
       let rate = Int(CommandLine.arguments[idx + 1]) {
        return rate
    }
    return 16000
}()

class AudioCapturer: NSObject, SCStreamDelegate, SCStreamOutput {
    var stream: SCStream?
    var buffer: [Float] = []
    let lock = NSLock()
    let outputRate: Int
    var running = true
    var flushTimer: DispatchSourceTimer?

    init(outputRate: Int) {
        self.outputRate = outputRate
        super.init()
    }

    func start() async throws {
        let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)

        let filter = SCContentFilter(display: content.displays[0], excludingApplications: [], exceptingWindows: [])
        let config = SCStreamConfiguration()
        config.capturesAudio = true
        config.excludesCurrentProcessAudio = true
        config.channelCount = 1
        config.sampleRate = outputRate

        stream = SCStream(filter: filter, configuration: config, delegate: self)
        try stream?.addStreamOutput(self, type: .audio, sampleHandlerQueue: .global(qos: .userInteractive))
        try await stream?.startCapture()

        // Flush system audio to stdout every 100ms
        let timer = DispatchSource.makeTimerSource(queue: DispatchQueue.global(qos: .userInteractive))
        timer.schedule(deadline: .now(), repeating: 0.1)
        timer.setEventHandler { [weak self] in
            guard let self = self, self.running else {
                timer.cancel()
                return
            }
            self.flush()
        }
        timer.resume()
        self.flushTimer = timer

        FileHandle.standardError.write("READY\n".data(using: .utf8)!)
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of type: SCStreamOutputType) {
        guard type == .audio else { return }
        guard let blockBuffer = CMSampleBufferGetDataBuffer(sampleBuffer) else { return }

        var length = 0
        var dataPointer: UnsafeMutablePointer<Int8>?
        CMBlockBufferGetDataPointer(blockBuffer, atOffset: 0, lengthAtOffsetOut: nil, totalLengthOut: &length, dataPointerOut: &dataPointer)

        guard let ptr = dataPointer else { return }
        let floatCount = length / MemoryLayout<Float>.size
        let floatPtr = UnsafeRawPointer(ptr).bindMemory(to: Float.self, capacity: floatCount)
        let samples = Array(UnsafeBufferPointer(start: floatPtr, count: floatCount))

        lock.lock()
        buffer.append(contentsOf: samples)
        lock.unlock()
    }

    func flush() {
        lock.lock()
        let data = buffer
        buffer.removeAll(keepingCapacity: true)
        lock.unlock()

        if data.isEmpty { return }

        data.withUnsafeBufferPointer { ptr in
            let raw = Data(buffer: ptr)
            FileHandle.standardOutput.write(raw)
        }
    }

    func stop() async {
        running = false
        flushTimer?.cancel()
        flushTimer = nil
        try? await stream?.stopCapture()
    }

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        FileHandle.standardError.write("ERROR: \(error.localizedDescription)\n".data(using: .utf8)!)
        running = false
    }
}

let capturer = AudioCapturer(outputRate: sampleRate)

signal(SIGINT) { _ in
    FileHandle.standardError.write("STOPPING\n".data(using: .utf8)!)
    exit(0)
}

Task {
    do {
        try await capturer.start()
    } catch {
        FileHandle.standardError.write("FATAL: \(error.localizedDescription)\n".data(using: .utf8)!)
        exit(1)
    }
}

RunLoop.main.run()
