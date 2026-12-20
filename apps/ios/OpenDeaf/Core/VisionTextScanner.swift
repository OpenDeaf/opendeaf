// SPDX-License-Identifier: Apache-2.0
import Foundation
import Vision
import ImageIO

struct ScannedTextResult: Sendable {
  let text: String
  let lineCount: Int
  let averageConfidence: Float
  let elapsedMs: Double
}

enum VisionTextScanner {
  struct Line {
    let text: String
    let box: CGRect
    let confidence: Float
  }

  enum ScanError: LocalizedError {
    case invalid, blank
    var errorDescription: String? {
      switch self {
      case .invalid: return "讀唔到相片，請再試。 / Couldn’t read this photo. Try again."
      case .blank: return "睇唔清文字，請靠近再影。 / No clear text. Move closer and retry."
      }
    }
  }

  static func assemble(_ lines: [Line], started: TimeInterval) throws -> ScannedTextResult {
    let sorted = lines.filter {
      $0.box.height >= 0.005 && $0.box.width >= 0.002 && !$0.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }.sorted { $0.box.midY > $1.box.midY }
    guard !sorted.isEmpty else { throw ScanError.blank }
    // Vision uses a bottom-left origin. Group against a fixed row anchor to avoid drift.
    var rows: [[Line]] = []
    for line in sorted {
      if let anchor = rows.last?.first?.box,
         anchor.midY - line.box.midY < 0.5 * min(anchor.height, line.box.height) {
        rows[rows.count - 1].append(line)
      } else {
        rows.append([line])
      }
    }
    var text = ""
    var previous: CGRect?
    for row in rows {
      let box = row.reduce(CGRect.null) { $0.union($1.box) }
      if let previous {
        text += previous.minY - box.maxY > max(previous.height, box.height) ? "\n\n" : "\n"
      }
      var left: CGRect?
      for line in row.sorted(by: { $0.box.minX < $1.box.minX }) {
        if let left {
          // Keep distinct columns separate without splitting ordinary word gaps.
          text += line.box.minX - left.maxX > max(0.08, 2 * box.height) ? "\t" : " "
        }
        text += line.text
        left = line.box
      }
      previous = box
    }
    return ScannedTextResult(text: text, lineCount: rows.count,
      averageConfidence: sorted.reduce(0) { $0 + $1.confidence } / Float(sorted.count),
      elapsedMs: (ProcessInfo.processInfo.systemUptime - started) * 1000)
  }

  static func scan(_ data: Data) throws -> ScannedTextResult {
    let start = ProcessInfo.processInfo.systemUptime
    guard let source = CGImageSourceCreateWithData(data as CFData, nil),
          let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else { throw ScanError.invalid }
    let props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any]
    let orientation = CGImagePropertyOrientation(rawValue: props?[kCGImagePropertyOrientation] as? UInt32 ?? 1) ?? .up
    return try scan(image, orientation: orientation, started: start)
  }

  static func scan(_ image: CGImage, orientation: CGImagePropertyOrientation,
                   started: TimeInterval = ProcessInfo.processInfo.systemUptime) throws -> ScannedTextResult {
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = true
    request.recognitionLanguages = ["zh-Hant", "zh-Hans", "en-US"]
    try VNImageRequestHandler(cgImage: image, orientation: orientation).perform([request])
    let lines = (request.results ?? []).compactMap { observation -> Line? in
      guard let best = observation.topCandidates(1).first else { return nil }
      return Line(text: best.string.trimmingCharacters(in: .whitespacesAndNewlines),
                  box: observation.boundingBox, confidence: best.confidence)
    }
    return try assemble(lines, started: started)
  }
}
