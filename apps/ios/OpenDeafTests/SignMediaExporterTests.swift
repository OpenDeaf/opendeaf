import AVFoundation
import CoreGraphics
import ImageIO
import XCTest
@testable import OpenDeaf

final class SignMediaExporterTests: XCTestCase {
  private func makeTestImage(width: Int = 128, height: Int = 128, red: CGFloat = 0.2) -> CGImage {
    let colorSpace = CGColorSpaceCreateDeviceRGB()
    let ctx = CGContext(
      data: nil,
      width: width,
      height: height,
      bitsPerComponent: 8,
      bytesPerRow: width * 4,
      space: colorSpace,
      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    )!
    ctx.setFillColor(red: red, green: 0.6, blue: 0.7, alpha: 1.0)
    ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))
    return ctx.makeImage()!
  }

  func testSamplingPlanAutoFitsWhatsAppGIFUnderSixSeconds() {
    let fitted = SignExportCompositor.samplingPlan(
      sourceDurationSeconds: 6.73,
      speed: .normal,
      format: .whatsappMP4,
      fitForWhatsAppGIF: true
    )
    XCTAssertLessThanOrEqual(fitted.outputDuration, 5.85)
    XCTAssertGreaterThan(fitted.effectiveRate, 1.1)

    let normal = SignExportCompositor.samplingPlan(
      sourceDurationSeconds: 3.6,
      speed: .normal,
      format: .whatsappMP4,
      fitForWhatsAppGIF: true
    )
    XCTAssertEqual(normal.outputDuration, 3.6, accuracy: 0.1)
    XCTAssertEqual(normal.effectiveRate, 1.0, accuracy: 1e-4)
  }

  func testCardCompositorProducesExactDimensionsWithCantoneseCaption() {
    let raw = makeTestImage(width: 200, height: 240)
    let composed = SignExportCompositor.composeCardFrame(
      avatarSnapshot: raw,
      canvasSize: SignExportFormat.whatsappMP4.canvasSize,
      caption: "返屋企食飯",
      languageBadge: "HKSL",
      includeCaption: true,
      isLightSurface: true
    )
    XCTAssertNotNil(composed)
    XCTAssertEqual(composed?.width, 540)
    XCTAssertEqual(composed?.height, 640)
  }

  func testGIFStreamWriterCreatesLoopingMultiFrameGIF() throws {
    let url = FileManager.default.temporaryDirectory
      .appendingPathComponent("test_opendeaf_\(UUID().uuidString).gif")
    defer { try? FileManager.default.removeItem(at: url) }

    let writer = try SignGIFStreamWriter(fileURL: url, fps: 15, expectedFrameCount: 4)
    for i in 0..<4 {
      let frame = makeTestImage(width: 160, height: 180, red: CGFloat(i) * 0.25)
      writer.append(frame: frame)
    }
    let bytes = try writer.finalize()
    XCTAssertGreaterThan(bytes, 200)

    let source = try XCTUnwrap(CGImageSourceCreateWithURL(url as CFURL, nil))
    XCTAssertEqual(CGImageSourceGetCount(source), 4)
    let props = CGImageSourceCopyProperties(source, nil) as? [CFString: Any]
    let gifDict = props?[kCGImagePropertyGIFDictionary] as? [CFString: Any]
    XCTAssertEqual(gifDict?[kCGImagePropertyGIFLoopCount] as? Int, 0)
  }

  func testMP4StreamWriterCreatesSilentH264Video() async throws {
    let url = FileManager.default.temporaryDirectory
      .appendingPathComponent("test_opendeaf_\(UUID().uuidString).mp4")
    defer { try? FileManager.default.removeItem(at: url) }

    let size = CGSize(width: 240, height: 320)
    let writer = try SignMP4StreamWriter(fileURL: url, size: size, fps: 24)
    for i in 0..<6 {
      let frame = makeTestImage(width: 240, height: 320, red: CGFloat(i) * 0.15)
      try await writer.append(frame: frame)
    }
    let bytes = try await writer.finalize()
    XCTAssertGreaterThan(bytes, 1000)

    let asset = AVURLAsset(url: url)
    let videoTracks = try await asset.loadTracks(withMediaType: .video)
    let audioTracks = try await asset.loadTracks(withMediaType: .audio)
    XCTAssertEqual(videoTracks.count, 1)
    XCTAssertEqual(audioTracks.count, 0)
    let naturalSize = try await videoTracks[0].load(.naturalSize)
    XCTAssertEqual(Int(naturalSize.width), 240)
    XCTAssertEqual(Int(naturalSize.height), 320)
  }
}
