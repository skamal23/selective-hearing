import CoreGraphics
import CoreImage
import CoreVideo
import Foundation
import ImageIO
import Vision

private let maximumLineBytes = 1_048_576
private let maximumDimension = 8_192
private let maximumPixels = 64_000_000

private struct MaskRequest: Decodable {
    let requestID: UInt64
    let inputPath: String
    let outputPath: String
    let faceX: Double
    let faceY: Double

    enum CodingKeys: String, CodingKey {
        case requestID = "request_id"
        case inputPath = "input_path"
        case outputPath = "output_path"
        case faceX = "face_x"
        case faceY = "face_y"
    }
}

private struct MaskResponse: Encodable {
    let requestID: UInt64
    let status: String
    let outputPath: String?
    let message: String?

    enum CodingKeys: String, CodingKey {
        case requestID = "request_id"
        case status
        case outputPath = "output_path"
        case message
    }
}

private enum MaskError: Error {
    case invalidRequest(String)
    case processing(String)

    var message: String {
        switch self {
        case .invalidRequest(let message), .processing(let message): message
        }
    }
}

private let encoder = JSONEncoder()
private let decoder = JSONDecoder()

// Requests are processed sequentially by the stdin loop, so the cached Core
// Image context never crosses an execution boundary.
private final class MaskRenderer: @unchecked Sendable {
    let context = CIContext(options: [.cacheIntermediates: false])
}

private let renderer = MaskRenderer()

private func emit(_ response: MaskResponse) {
    guard let data = try? encoder.encode(response),
          let line = String(data: data, encoding: .utf8) else {
        fputs("Could not encode person-mask response\n", stderr)
        return
    }
    print(line)
    fflush(stdout)
}

private func validatedRequest(_ request: MaskRequest) throws -> (URL, URL) {
    guard request.faceX.isFinite, request.faceY.isFinite,
          (0 ... 1).contains(request.faceX),
          (0 ... 1).contains(request.faceY) else {
        throw MaskError.invalidRequest("Face point must be finite and normalized")
    }

    let input = URL(fileURLWithPath: request.inputPath).standardizedFileURL
    let output = URL(fileURLWithPath: request.outputPath).standardizedFileURL
    guard input != output else {
        throw MaskError.invalidRequest("Input and output paths must differ")
    }
    guard output.pathExtension.lowercased() == "png" else {
        throw MaskError.invalidRequest("Mask output must be a PNG file")
    }
    guard (try? input.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true else {
        throw MaskError.invalidRequest("Input image must be an existing regular file")
    }
    guard FileManager.default.fileExists(atPath: output.deletingLastPathComponent().path) else {
        throw MaskError.invalidRequest("Mask output directory does not exist")
    }
    return (input, output)
}

private func loadImage(_ url: URL) throws -> CGImage {
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
          let image = CGImageSourceCreateImageAtIndex(source, 0, [
            kCGImageSourceShouldCacheImmediately: true,
          ] as CFDictionary) else {
        throw MaskError.processing("Input image could not be decoded")
    }
    guard image.width > 0, image.height > 0,
          image.width <= maximumDimension, image.height <= maximumDimension,
          image.width * image.height <= maximumPixels else {
        throw MaskError.invalidRequest("Input image dimensions are unsupported")
    }
    return image
}

private func instanceAtFacePoint(
    _ observation: VNInstanceMaskObservation,
    faceX: Double,
    faceY: Double
) throws -> IndexSet {
    let buffer = observation.instanceMask
    CVPixelBufferLockBaseAddress(buffer, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }

    guard CVPixelBufferGetPixelFormatType(buffer) == kCVPixelFormatType_OneComponent8,
          let base = CVPixelBufferGetBaseAddress(buffer) else {
        throw MaskError.processing("Vision returned an unsupported instance mask")
    }
    let width = CVPixelBufferGetWidth(buffer)
    let height = CVPixelBufferGetHeight(buffer)
    let bytesPerRow = CVPixelBufferGetBytesPerRow(buffer)
    let x = min(max(Int(faceX * Double(width)), 0), width - 1)
    let y = min(max(Int(faceY * Double(height)), 0), height - 1)
    let pixels = base.assumingMemoryBound(to: UInt8.self)
    let label = pixels[y * bytesPerRow + x]
    guard label > 0 else {
        throw MaskError.processing("No person mask contains the face point")
    }
    return IndexSet(integer: Int(label))
}

private func writeMask(_ buffer: CVPixelBuffer, output: URL) throws {
    let luminance = CIImage(cvPixelBuffer: buffer)
    let image = luminance.applyingFilter("CIColorMatrix", parameters: [
        "inputRVector": CIVector(x: 0, y: 0, z: 0, w: 0),
        "inputGVector": CIVector(x: 0, y: 0, z: 0, w: 0),
        "inputBVector": CIVector(x: 0, y: 0, z: 0, w: 0),
        "inputAVector": CIVector(x: 1, y: 0, z: 0, w: 0),
        "inputBiasVector": CIVector(x: 1, y: 1, z: 1, w: 0),
    ])
    let temporary = output
        .deletingLastPathComponent()
        .appendingPathComponent(".\(output.lastPathComponent).\(UUID().uuidString).tmp.png")
    defer { try? FileManager.default.removeItem(at: temporary) }

    try renderer.context.writePNGRepresentation(
        of: image,
        to: temporary,
        format: .RGBA8,
        colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!,
        options: [:]
    )
    if FileManager.default.fileExists(atPath: output.path) {
        try FileManager.default.removeItem(at: output)
    }
    try FileManager.default.moveItem(at: temporary, to: output)
}

private func process(_ request: MaskRequest) throws {
    let (input, output) = try validatedRequest(request)
    let image = try loadImage(input)
    let handler = VNImageRequestHandler(cgImage: image, orientation: .up, options: [:])
    let visionRequest = VNGeneratePersonInstanceMaskRequest()
    try handler.perform([visionRequest])
    guard let observation = visionRequest.results?.first else {
        throw MaskError.processing("Vision found no people in the frame")
    }
    let instances = try instanceAtFacePoint(
        observation,
        faceX: request.faceX,
        faceY: request.faceY
    )
    let scaled = try observation.generateScaledMaskForImage(
        forInstances: instances,
        from: handler
    )
    try writeMask(scaled, output: output)
}

while let line = readLine(strippingNewline: true) {
    autoreleasepool {
        guard line.utf8.count <= maximumLineBytes,
              let data = line.data(using: .utf8),
              let request = try? decoder.decode(MaskRequest.self, from: data) else {
            emit(MaskResponse(
                requestID: 0,
                status: "error",
                outputPath: nil,
                message: "Malformed request JSON"
            ))
            return
        }

        do {
            try process(request)
            emit(MaskResponse(
                requestID: request.requestID,
                status: "ok",
                outputPath: request.outputPath,
                message: nil
            ))
        } catch let error as MaskError {
            emit(MaskResponse(
                requestID: request.requestID,
                status: "error",
                outputPath: nil,
                message: error.message
            ))
        } catch {
            emit(MaskResponse(
                requestID: request.requestID,
                status: "error",
                outputPath: nil,
                message: "Person segmentation failed"
            ))
            fputs("Person segmentation failed: \(error)\n", stderr)
        }
    }
}
