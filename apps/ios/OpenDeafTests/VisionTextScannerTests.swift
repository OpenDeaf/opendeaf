// SPDX-License-Identifier: Apache-2.0
import XCTest
import CoreText
import ImageIO
@testable import OpenDeaf

final class VisionTextScannerTests: XCTestCase {
  func testRowsAndNoise() throws {
    func line(_ text: String, _ x: CGFloat, _ y: CGFloat, _ height: CGFloat = 0.05) -> VisionTextScanner.Line {
      .init(text: text, box: CGRect(x: x, y: y, width: 0.1, height: height), confidence: 0.75)
    }
    let result = try VisionTextScanner.assemble([
      line("B", 0.6, 0.81), line("C", 0.1, 0.4), line("A", 0.1, 0.8), line("D", 0.22, 0.8), line(".", 0, 0, 0.001)
    ], started: ProcessInfo.processInfo.systemUptime)
    XCTAssertEqual(result.text, "A D\tB\n\nC")
    XCTAssertEqual(result.lineCount, 2)
    XCTAssertEqual(result.averageConfidence, 0.75)
    XCTAssertThrowsError(try VisionTextScanner.assemble([], started: 0))
  }

  @MainActor
  func testScanPreviewsLocallyWhenSparkIsUnreachable() async throws {
    let suite = "OpenDeafScan.\(UUID().uuidString)"
    let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
    defer { defaults.removePersistentDomain(forName: suite) }
    let manager = OfflineBundleManager(userDefaults: defaults, searchDirectories: [], autoScan: false)
    let vm = AppViewModel(autoScheduleInitialPlan: false, offlineBundleManager: manager)
    vm.submitScan(.init(text: "藥", lineCount: 1, averageConfidence: 0.2, elapsedMs: 10))
    XCTAssertEqual(vm.activeEngineMode, .onDevice)
    XCTAssertEqual(vm.activeCaptionText, "藥")
    XCTAssertEqual(vm.signLanguage, .hksl)
    XCTAssertTrue(vm.statusBanner?.contains("核對") == true)
    let clock = ContinuousClock()
    let deadline = clock.now.advanced(by: .seconds(2))
    while vm.lastOfflinePlan == nil && clock.now < deadline {
      try await Task.sleep(for: .milliseconds(5))
    }
    let plan = try XCTUnwrap(vm.lastOfflinePlan)
    XCTAssertEqual(plan.sourceText, "藥")
    XCTAssertEqual(plan.signLanguage, .hksl)
    XCTAssertGreaterThan(plan.targetFrameCount, 0)
    vm.clearStage()
  }

  func testTraditionalChineseVoucher() throws {
    let ctx = try XCTUnwrap(CGContext(data: nil, width: 1200, height: 240, bitsPerComponent: 8,
      bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
    ctx.setFillColor(gray: 1, alpha: 1)
    ctx.fill(CGRect(x: 0, y: 0, width: 1200, height: 240))
    let blank = try XCTUnwrap(ctx.makeImage())
    XCTAssertThrowsError(try VisionTextScanner.scan(blank, orientation: .up)) {
      XCTAssertEqual($0 as? VisionTextScanner.ScanError, .blank)
    }
    ctx.setFillColor(gray: 0, alpha: 1)
    let font = CTFontCreateWithName("PingFangTC-Medium" as CFString, 92, nil)
    let label = NSAttributedString(string: "長者醫療券 HK$2,000",
      attributes: [NSAttributedString.Key(kCTFontAttributeName as String): font])
    ctx.textPosition = CGPoint(x: 40, y: 90)
    CTLineDraw(CTLineCreateWithAttributedString(label), ctx)
    let data = NSMutableData()
    let output = try XCTUnwrap(CGImageDestinationCreateWithData(data, "public.png" as CFString, 1, nil))
    CGImageDestinationAddImage(output, try XCTUnwrap(ctx.makeImage()), nil)
    XCTAssertTrue(CGImageDestinationFinalize(output))
    let result = try VisionTextScanner.scan(data as Data)
    let compact = result.text.filter { !$0.isWhitespace }
    XCTAssertTrue(compact.contains("長者醫療券"), result.text)
    XCTAssertTrue(compact.contains("2,000"), result.text)
    XCTAssertGreaterThan(result.elapsedMs, 0)

    // A camera can store upside-down pixels plus EXIF orientation, without rotating the raster.
    let upright = try XCTUnwrap(ctx.makeImage())
    ctx.translateBy(x: 1200, y: 240)
    ctx.rotate(by: .pi)
    ctx.draw(upright, in: CGRect(x: 0, y: 0, width: 1200, height: 240))
    let jpeg = NSMutableData()
    let destination = try XCTUnwrap(CGImageDestinationCreateWithData(jpeg, "public.jpeg" as CFString, 1, nil))
    CGImageDestinationAddImage(destination, try XCTUnwrap(ctx.makeImage()),
                               [kCGImagePropertyOrientation: CGImagePropertyOrientation.down.rawValue] as CFDictionary)
    XCTAssertTrue(CGImageDestinationFinalize(destination))
    let rotated = try VisionTextScanner.scan(jpeg as Data)
    XCTAssertTrue(rotated.text.filter { !$0.isWhitespace }.contains("長者醫療券"), rotated.text)
    XCTAssertTrue(rotated.text.contains("2,000"), rotated.text)
  }
}
