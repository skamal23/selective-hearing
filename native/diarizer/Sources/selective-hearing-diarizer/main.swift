import AVFoundation
import FluidAudio
import Foundation

private struct OutputSegment: Codable {
    let speakerId: String
    let startSeconds: Double
    let endSeconds: Double

    enum CodingKeys: String, CodingKey {
        case speakerId = "speaker_id"
        case startSeconds = "start_seconds"
        case endSeconds = "end_seconds"
    }
}

private struct Output: Codable {
    let schemaVersion = 1
    let engine = "FluidAudio"
    let engineVersion = "5fc19fcde8aff5970ab18c974b109891479384c2"
    let durationSeconds: Double
    let processingSeconds: Double
    let speakers: [String]
    let segments: [OutputSegment]

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case engine
        case engineVersion = "engine_version"
        case durationSeconds = "duration_seconds"
        case processingSeconds = "processing_seconds"
        case speakers
        case segments
    }
}

@main
private enum SelectiveHearingDiarizer {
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

            var config = OfflineDiarizerConfig.default
            config.exclusiveSegments = false
            let manager = OfflineDiarizerManager(config: config)
            try await manager.prepareModels()

            let start = ContinuousClock.now
            let result = try await manager.process(input)
            let elapsed = start.duration(to: .now)
            let seconds = Double(elapsed.components.seconds)
                + Double(elapsed.components.attoseconds) / 1e18
            let segments = result.segments.map {
                OutputSegment(
                    speakerId: $0.speakerId,
                    startSeconds: Double($0.startTimeSeconds),
                    endSeconds: Double($0.endTimeSeconds)
                )
            }.sorted {
                ($0.startSeconds, $0.endSeconds, $0.speakerId)
                    < ($1.startSeconds, $1.endSeconds, $1.speakerId)
            }
            let speakers = Array(Set(segments.map(\.speakerId))).sorted()
            guard !speakers.isEmpty, !segments.isEmpty else {
                throw HelperError.noSpeech
            }

            let payload = Output(
                durationSeconds: duration,
                processingSeconds: seconds,
                speakers: speakers,
                segments: segments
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
            try data.write(to: temporary, options: .atomic)
            if FileManager.default.fileExists(atPath: output.path) {
                try FileManager.default.removeItem(at: output)
            }
            try FileManager.default.moveItem(at: temporary, to: output)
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
            return "Usage: selective-hearing-diarizer input.wav output.json"
        case .missingInput(let path):
            return "Input audio does not exist: \(path)"
        case .invalidAudio:
            return "Input audio is empty or has an invalid sample rate"
        case .noSpeech:
            return "No speech was detected in the input audio"
        }
    }
}
