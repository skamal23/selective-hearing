import AVFoundation
import FluidAudio
import Foundation

private let fluidAudioRevision = "5fc19fcde8aff5970ab18c974b109891479384c2"
private let modelName = "parakeet-tdt-0.6b-v3-coreml"

private struct OutputToken: Encodable {
    let text: String
    let startSeconds: Double
    let endSeconds: Double
    let confidence: Float

    enum CodingKeys: String, CodingKey {
        case text
        case startSeconds = "start_seconds"
        case endSeconds = "end_seconds"
        case confidence
    }
}

private struct Output: Encodable {
    let schemaVersion = 1
    let engine = "FluidAudio"
    let engineVersion = fluidAudioRevision
    let model = modelName
    let durationSeconds: Double
    let processingSeconds: Double
    let tokens: [OutputToken]

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case engine
        case engineVersion = "engine_version"
        case model
        case durationSeconds = "duration_seconds"
        case processingSeconds = "processing_seconds"
        case tokens
    }
}

private struct ProgressOutput: Encodable {
    let type = "progress"
    let value: Double
    let message: String
}

private struct PendingWord {
    var text: String
    var startSeconds: Double
    var endSeconds: Double
    var confidenceTotal: Double
    var tokenCount: Int
}

private func emitProgress(_ value: Double, _ message: String) {
    let output = ProgressOutput(value: min(max(value, 0), 1), message: message)
    guard let data = try? JSONEncoder().encode(output) else { return }
    FileHandle.standardOutput.write(data)
    FileHandle.standardOutput.write(Data([0x0A]))
}

private func normalizedPiece(_ token: String) -> (text: String, startsWord: Bool) {
    let startsWord = token.hasPrefix("▁") || token.hasPrefix(" ")
    let text = token
        .replacingOccurrences(of: "▁", with: "")
        .trimmingCharacters(in: .whitespacesAndNewlines)
    return (text, startsWord)
}

private func aggregateWords(_ timings: [TokenTiming]) -> [OutputToken] {
    var words: [OutputToken] = []
    var pending: PendingWord?

    func flush() {
        guard let value = pending, !value.text.isEmpty else {
            pending = nil
            return
        }
        let averageConfidence = Float(
            value.confidenceTotal / Double(max(value.tokenCount, 1))
        )
        words.append(
            OutputToken(
                text: value.text,
                startSeconds: value.startSeconds,
                endSeconds: max(value.endSeconds, value.startSeconds + 0.001),
                confidence: min(max(averageConfidence, 0), 1)
            )
        )
        pending = nil
    }

    for timing in timings.sorted(by: {
        ($0.startTime, $0.endTime) < ($1.startTime, $1.endTime)
    }) {
        if timing.token.isEmpty || timing.token == "<blank>" || timing.token == "<pad>" {
            continue
        }
        let piece = normalizedPiece(timing.token)
        guard !piece.text.isEmpty else { continue }
        if piece.startsWord, pending != nil {
            flush()
        }
        if pending == nil {
            pending = PendingWord(
                text: piece.text,
                startSeconds: max(0, timing.startTime),
                endSeconds: max(0, timing.endTime),
                confidenceTotal: Double(timing.confidence),
                tokenCount: 1
            )
        } else if var value = pending {
            value.text += piece.text
            value.endSeconds = max(value.endSeconds, timing.endTime)
            value.confidenceTotal += Double(timing.confidence)
            value.tokenCount += 1
            pending = value
        }
    }
    flush()
    return words
}

@main
private enum SelectiveHearingTranscriber {
    static func main() async {
        do {
            guard CommandLine.arguments.count == 3 else {
                throw HelperError.usage
            }
            let input = URL(fileURLWithPath: CommandLine.arguments[1]).standardizedFileURL
            let output = URL(fileURLWithPath: CommandLine.arguments[2]).standardizedFileURL
            guard FileManager.default.fileExists(atPath: input.path) else {
                throw HelperError.missingInput(input.path)
            }

            let audioFile = try AVAudioFile(forReading: input)
            let sampleRate = audioFile.processingFormat.sampleRate
            guard sampleRate > 0, audioFile.length > 0 else {
                throw HelperError.invalidAudio
            }
            let duration = Double(audioFile.length) / sampleRate

            emitProgress(0.02, "Preparing the private transcription model")
            let models = try await AsrModels.downloadAndLoad(
                version: .v3,
                encoderPrecision: .int8,
                progressHandler: { progress in
                    let message: String
                    switch progress.phase {
                    case .listing:
                        message = "Checking the private transcription model"
                    case .downloading:
                        message = "Downloading the private transcription model"
                    case .compiling:
                        message = "Optimizing transcription for this Mac"
                    }
                    emitProgress(0.02 + progress.fractionCompleted * 0.28, message)
                }
            )
            let manager = AsrManager(config: .default)
            try await manager.loadModels(models)
            emitProgress(0.32, "Transcribing locally")

            let started = ContinuousClock.now
            var decoderState = try TdtDecoderState(
                decoderLayers: models.version.decoderLayers
            )
            let result = try await manager.transcribe(
                input,
                decoderState: &decoderState
            )
            let elapsed = started.duration(to: .now)
            let processingSeconds = Double(elapsed.components.seconds)
                + Double(elapsed.components.attoseconds) / 1e18
            let words = aggregateWords(result.tokenTimings ?? [])
            guard !words.isEmpty else {
                throw HelperError.noSpeech
            }
            emitProgress(0.96, "Linking words to speakers")

            let payload = Output(
                durationSeconds: duration,
                processingSeconds: processingSeconds,
                tokens: words
            )
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let data = try encoder.encode(payload)
            try FileManager.default.createDirectory(
                at: output.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )
            let temporary = output.deletingLastPathComponent()
                .appendingPathComponent(".\(output.lastPathComponent).\(UUID().uuidString)")
            try data.write(to: temporary, options: Data.WritingOptions.atomic)
            if FileManager.default.fileExists(atPath: output.path) {
                try FileManager.default.removeItem(at: output)
            }
            try FileManager.default.moveItem(at: temporary, to: output)
            emitProgress(1, "Transcript ready")
        } catch {
            FileHandle.standardError.write(Data("\(error.localizedDescription)\n".utf8))
            Foundation.exit(1)
        }
    }
}

private enum HelperError: LocalizedError {
    case usage
    case missingInput(String)
    case invalidAudio
    case noSpeech

    var errorDescription: String? {
        switch self {
        case .usage:
            return "Usage: selective-hearing-transcriber input.wav output.json"
        case .missingInput(let path):
            return "Input audio does not exist: \(path)"
        case .invalidAudio:
            return "Input audio is empty or has an invalid sample rate"
        case .noSpeech:
            return "No speech could be transcribed from this video"
        }
    }
}
