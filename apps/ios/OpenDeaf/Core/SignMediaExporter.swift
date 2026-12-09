import AVFoundation
import CoreGraphics
import ImageIO
import Photos
import SwiftUI
import UIKit
import UniformTypeIdentifiers

// MARK: - Export Format & Options

public enum SignExportFormat: String, CaseIterable, Identifiable, Sendable {
  case whatsappSticker
  case whatsappMP4
  case animatedGIF

  public var id: String { rawValue }

  public var shortTitle: String {
    switch self {
    case .whatsappSticker: return "Sticker"
    case .whatsappMP4: return "WhatsApp GIF"
    case .animatedGIF: return "GIF (.gif)"
    }
  }

  public var detailSubtitle: String {
    switch self {
    case .whatsappSticker: return "512×512 Animated WebP · Native WhatsApp Sticker Pack"
    case .whatsappMP4: return "Silent MP4 · WhatsApp GIF toggle"
    case .animatedGIF: return "Looping .gif · Photos & iMessage"
    }
  }

  public var fileExtension: String {
    switch self {
    case .whatsappSticker: return "webp"
    case .whatsappMP4: return "mp4"
    case .animatedGIF: return "gif"
    }
  }

  public var fps: Int {
    switch self {
    case .whatsappSticker: return 12
    case .whatsappMP4: return 24
    case .animatedGIF: return 15
    }
  }

  public var canvasSize: CGSize {
    switch self {
    case .whatsappSticker: return CGSize(width: 512, height: 512)
    case .whatsappMP4: return CGSize(width: 540, height: 640)
    case .animatedGIF: return CGSize(width: 480, height: 540)
    }
  }
}

public struct SignExportOptions: Equatable, Sendable {
  public var format: SignExportFormat
  public var caption: String
  public var languageBadge: String
  public var includeCaption: Bool
  public var fitForWhatsAppGIF: Bool
  public var isLightSurface: Bool
  public var speed: PlaybackSpeed

  public init(
    format: SignExportFormat = .whatsappMP4,
    caption: String,
    languageBadge: String = "HKSL",
    includeCaption: Bool = false,
    fitForWhatsAppGIF: Bool = true,
    isLightSurface: Bool = true,
    speed: PlaybackSpeed = .normal
  ) {
    self.format = format
    self.caption = caption
    self.languageBadge = languageBadge
    self.includeCaption = includeCaption
    self.fitForWhatsAppGIF = fitForWhatsAppGIF
    self.isLightSurface = isLightSurface
    self.speed = speed
  }
}

public struct SignExportResult: Sendable {
  public let fileURL: URL
  public let format: SignExportFormat
  public let durationSeconds: Double
  public let frameCount: Int
  public let fileSizeBytes: Int64

  public var formattedFileSize: String {
    ByteCountFormatter.string(fromByteCount: fileSizeBytes, countStyle: .file)
  }
}

public enum SignExportError: LocalizedError {
  case stageUnavailable
  case noPlayableMotion
  case snapshotFailed
  case writerInitFailed(String)
  case frameAppendFailed
  case finalizeFailed(String)
  case photosPermissionDenied
  case cancelled

  public var errorDescription: String? {
    switch self {
    case .stageUnavailable:
      return "3D avatar stage is not ready yet. Wait for the signer to load and try again."
    case .noPlayableMotion:
      return "Generate or select a sign before exporting."
    case .snapshotFailed:
      return "Could not capture a 3D avatar frame."
    case .writerInitFailed(let detail):
      return "Could not initialize exporter (\(detail))."
    case .frameAppendFailed:
      return "Failed while writing a video or GIF frame."
    case .finalizeFailed(let detail):
      return "Could not finalize export (\(detail))."
    case .photosPermissionDenied:
      return "Photos permission is needed to save. Enable Photos (Add Only) in iOS Settings."
    case .cancelled:
      return "Export cancelled."
    }
  }
}

// MARK: - Stage Export Bridge

@MainActor
public protocol SignStageExportHandler: AnyObject {
  var canExportCurrentSign: Bool { get }
  var currentSignDurationSeconds: Double { get }
  func exportCurrentSign(
    options: SignExportOptions,
    onProgress: @MainActor @escaping (Double) -> Void
  ) async throws -> SignExportResult
}

/// Decouples `SignStageView` / `SignExportSheet` from the live RealityKit `VRMStageController`.
@MainActor
public final class SignStageExportBridge: ObservableObject {
  public weak var handler: (any SignStageExportHandler)?

  public init() {}

  public var canExport: Bool {
    handler?.canExportCurrentSign ?? false
  }

  public var currentDurationSeconds: Double {
    handler?.currentSignDurationSeconds ?? 0
  }

  public func export(
    options: SignExportOptions,
    onProgress: @MainActor @escaping (Double) -> Void
  ) async throws -> SignExportResult {
    guard let handler else { throw SignExportError.stageUnavailable }
    return try await handler.exportCurrentSign(options: options, onProgress: onProgress)
  }
}

// MARK: - Card Frame Compositor

public enum SignExportCompositor {
  /// Background surface color matching OpenDeaf light/dark stage cards.
  public static func stageBackgroundColor(isLightSurface: Bool) -> UIColor {
    isLightSurface
      ? UIColor(red: 0.949, green: 0.984, blue: 0.976, alpha: 1.0)
      : UIColor(red: 0.055, green: 0.086, blue: 0.125, alpha: 1.0)
  }

  /// Compute exact frame count & source-time sampling schedule.
  public static func samplingPlan(
    sourceDurationSeconds: Double,
    speed: PlaybackSpeed,
    format: SignExportFormat,
    fitForWhatsAppGIF: Bool
  ) -> (frameCount: Int, outputDuration: Double, effectiveRate: Double) {
    let safeSource = max(0.35, sourceDurationSeconds)
    var effectiveRate = max(0.25, speed.rawValue)
    var outDuration = safeSource / effectiveRate
    // WhatsApp unlocks its native looping GIF toggle for MP4s <= 6.0s.
    if format == .whatsappMP4 && fitForWhatsAppGIF && outDuration > 5.8 {
      outDuration = 5.8
      effectiveRate = safeSource / outDuration
    }
    // WhatsApp animated stickers must stay <= 10.0s (<= 5.5s keeps 512x512 WebP super sharp < 500 KB).
    if format == .whatsappSticker && outDuration > 5.5 {
      outDuration = 5.5
      effectiveRate = safeSource / outDuration
    }
    let maxDuration = format == .animatedGIF ? 10.0 : (format == .whatsappSticker ? 9.5 : 14.0)
    if outDuration > maxDuration {
      outDuration = maxDuration
      effectiveRate = safeSource / outDuration
    }
    let frameCount = min(300, max(6, Int(round(outDuration * Double(format.fps)))))
    return (frameCount, Double(frameCount) / Double(format.fps), effectiveRate)
  }

  /// Composites one captured 3D avatar snapshot into an exact 512x512 RGBA rounded WhatsApp sticker
  /// with transparent outer corners so it floats cleanly inside WhatsApp chat bubbles.
  public static func composeStickerFrame(
    avatarSnapshot: CGImage,
    caption: String,
    includeCaption: Bool,
    isLightSurface: Bool
  ) -> CGImage? {
    let size = CGSize(width: 512, height: 512)
    let fullRect = CGRect(origin: .zero, size: size)
    let insetRect = fullRect.insetBy(dx: 16, dy: 16)
    let cornerRadius: CGFloat = 96

    let format = UIGraphicsImageRendererFormat()
    format.scale = 1.0
    format.opaque = false
    let renderer = UIGraphicsImageRenderer(size: size, format: format)

    let image = renderer.image { ctx in
      let cg = ctx.cgContext
      cg.clear(fullRect)

      let clipPath = UIBezierPath(roundedRect: insetRect, cornerRadius: cornerRadius)
      cg.saveGState()
      clipPath.addClip()

      // 1. Studio radial card surface inside the rounded sticker.
      let bgColor = stageBackgroundColor(isLightSurface: isLightSurface)
      bgColor.setFill()
      cg.fill(insetRect)

      let topGlow = isLightSurface
        ? UIColor(red: 0.78, green: 0.96, blue: 0.91, alpha: 0.60)
        : UIColor(red: 0.12, green: 0.45, blue: 0.42, alpha: 0.40)
      if let gradient = CGGradient(
        colorsSpace: CGColorSpaceCreateDeviceRGB(),
        colors: [topGlow.cgColor, bgColor.withAlphaComponent(0).cgColor] as CFArray,
        locations: [0.0, 1.0]
      ) {
        cg.drawRadialGradient(
          gradient,
          startCenter: CGPoint(x: insetRect.midX, y: insetRect.minY + insetRect.height * 0.22),
          startRadius: 8,
          endCenter: CGPoint(x: insetRect.midX, y: insetRect.minY + insetRect.height * 0.40),
          endRadius: insetRect.width * 0.68,
          options: []
        )
      }

      // 2. Centered 3D avatar (aspect-fill inside the rounded sticker frame).
      let srcW = CGFloat(avatarSnapshot.width)
      let srcH = CGFloat(avatarSnapshot.height)
      if srcW > 0 && srcH > 0 {
        let scale = max(insetRect.width / srcW, insetRect.height / srcH)
        let drawW = srcW * scale
        let drawH = srcH * scale
        let drawX = insetRect.midX - drawW * 0.5
        let drawY = insetRect.midY - drawH * (includeCaption ? 0.53 : 0.49)
        UIImage(cgImage: avatarSnapshot).draw(in: CGRect(x: drawX, y: drawY, width: drawW, height: drawH))
      }

      // 3. Optional bottom caption only when user explicitly turns subtitle ON.
      let trimmedCaption = caption.trimmingCharacters(in: .whitespacesAndNewlines)
      if includeCaption && !trimmedCaption.isEmpty {
        let scrimH = insetRect.height * 0.26
        let scrimRect = CGRect(
          x: insetRect.minX,
          y: insetRect.maxY - scrimH,
          width: insetRect.width,
          height: scrimH
        )
        let scrimSolid = isLightSurface
          ? UIColor(red: 0.96, green: 0.99, blue: 0.985, alpha: 0.94)
          : UIColor(red: 0.04, green: 0.07, blue: 0.11, alpha: 0.92)
        if let scrimGrad = CGGradient(
          colorsSpace: CGColorSpaceCreateDeviceRGB(),
          colors: [scrimSolid.withAlphaComponent(0).cgColor, scrimSolid.cgColor] as CFArray,
          locations: [0.0, 0.72]
        ) {
          cg.drawLinearGradient(
            scrimGrad,
            start: CGPoint(x: 0, y: scrimRect.minY),
            end: CGPoint(x: 0, y: scrimRect.maxY),
            options: []
          )
        }
        let fontSize: CGFloat = trimmedCaption.count <= 5 ? 40 : (trimmedCaption.count <= 10 ? 32 : 25)
        let para = NSMutableParagraphStyle()
        para.alignment = .center
        para.lineBreakMode = .byTruncatingTail
        let attrs: [NSAttributedString.Key: Any] = [
          .font: UIFont.systemFont(ofSize: fontSize, weight: .bold),
          .foregroundColor: isLightSurface ? UIColor(red: 0.07, green: 0.11, blue: 0.15, alpha: 1.0) : UIColor.white,
          .paragraphStyle: para,
        ]
        let maxW = insetRect.width - 40
        let measured = (trimmedCaption as NSString).boundingRect(
          with: CGSize(width: maxW, height: scrimH * 0.78),
          options: [.usesLineFragmentOrigin, .usesFontLeading],
          attributes: attrs,
          context: nil
        )
        (trimmedCaption as NSString).draw(
          with: CGRect(x: insetRect.minX + 20, y: insetRect.maxY - measured.height - 18, width: maxW, height: measured.height + 4),
          options: [.usesLineFragmentOrigin, .usesFontLeading],
          attributes: attrs,
          context: nil
        )
      }

      cg.restoreGState()

      // 4. Crisp subtle sticker outline rim so it pops on both light and dark WhatsApp wallpapers.
      let rimColor = isLightSurface
        ? UIColor(red: 0.18, green: 0.76, blue: 0.69, alpha: 0.42)
        : UIColor(red: 0.25, green: 0.85, blue: 0.78, alpha: 0.48)
      rimColor.setStroke()
      clipPath.lineWidth = 4.0
      clipPath.stroke()
    }
    return image.cgImage
  }

  /// Composites one captured 3D avatar snapshot into a crisp export card frame with caption + badge.
  public static func composeCardFrame(
    avatarSnapshot: CGImage,
    canvasSize: CGSize,
    caption: String,
    languageBadge: String,
    includeCaption: Bool,
    isLightSurface: Bool
  ) -> CGImage? {
    let width = max(16, Int(canvasSize.width))
    let height = max(16, Int(canvasSize.height))
    let rect = CGRect(x: 0, y: 0, width: width, height: height)

    let format = UIGraphicsImageRendererFormat()
    format.scale = 1.0
    format.opaque = true
    let renderer = UIGraphicsImageRenderer(size: rect.size, format: format)

    let image = renderer.image { ctx in
      let cg = ctx.cgContext

      // 1. Subtle studio radial background matching OpenDeaf card.
      let bgColor = stageBackgroundColor(isLightSurface: isLightSurface)
      bgColor.setFill()
      cg.fill(rect)

      let topGlow = isLightSurface
        ? UIColor(red: 0.78, green: 0.96, blue: 0.91, alpha: 0.55)
        : UIColor(red: 0.12, green: 0.45, blue: 0.42, alpha: 0.35)
      if let gradient = CGGradient(
        colorsSpace: CGColorSpaceCreateDeviceRGB(),
        colors: [topGlow.cgColor, bgColor.withAlphaComponent(0).cgColor] as CFArray,
        locations: [0.0, 1.0]
      ) {
        cg.drawRadialGradient(
          gradient,
          startCenter: CGPoint(x: rect.midX, y: rect.height * 0.22),
          startRadius: 10,
          endCenter: CGPoint(x: rect.midX, y: rect.height * 0.38),
          endRadius: max(rect.width, rect.height) * 0.68,
          options: []
        )
      }

      // 2. Draw captured 3D avatar centered with aspect-fill (slight upper bias so head + hands stay centered).
      let srcW = CGFloat(avatarSnapshot.width)
      let srcH = CGFloat(avatarSnapshot.height)
      if srcW > 0 && srcH > 0 {
        let scale = max(rect.width / srcW, rect.height / srcH)
        let drawW = srcW * scale
        let drawH = srcH * scale
        let drawX = (rect.width - drawW) * 0.5
        let drawY = (rect.height - drawH) * (includeCaption ? 0.46 : 0.50)
        UIImage(cgImage: avatarSnapshot).draw(in: CGRect(x: drawX, y: drawY, width: drawW, height: drawH))
      }

      // 3. Subtle top-left OpenDeaf brand pill.
      let badgeText = languageBadge.isEmpty ? "OpenDeaf" : "OpenDeaf · \(languageBadge)"
      let badgeFont = UIFont.monospacedSystemFont(ofSize: round(rect.width * 0.025), weight: .semibold)
      let badgeInk = isLightSurface
        ? UIColor(red: 0.05, green: 0.40, blue: 0.36, alpha: 1.0)
        : UIColor(red: 0.34, green: 0.91, blue: 0.82, alpha: 1.0)
      let badgeAttrs: [NSAttributedString.Key: Any] = [
        .font: badgeFont,
        .foregroundColor: badgeInk,
      ]
      let badgeSize = (badgeText as NSString).size(withAttributes: badgeAttrs)
      let pillRect = CGRect(
        x: 16,
        y: 16,
        width: badgeSize.width + 20,
        height: badgeSize.height + 10
      )
      let pillPath = UIBezierPath(roundedRect: pillRect, cornerRadius: pillRect.height * 0.5)
      (isLightSurface ? UIColor.white.withAlphaComponent(0.84) : UIColor(white: 0.08, alpha: 0.72)).setFill()
      pillPath.fill()
      badgeInk.withAlphaComponent(0.28).setStroke()
      pillPath.lineWidth = 1.0
      pillPath.stroke()
      (badgeText as NSString).draw(
        at: CGPoint(x: pillRect.minX + 10, y: pillRect.minY + 5),
        withAttributes: badgeAttrs
      )

      // 4. Optional crisp Cantonese caption overlay at the bottom with smooth gradient scrim.
      let trimmedCaption = caption.trimmingCharacters(in: .whitespacesAndNewlines)
      if includeCaption && !trimmedCaption.isEmpty {
        let scrimH = rect.height * 0.27
        let scrimRect = CGRect(x: 0, y: rect.height - scrimH, width: rect.width, height: scrimH)
        let scrimSolid = isLightSurface
          ? UIColor(red: 0.96, green: 0.99, blue: 0.985, alpha: 0.94)
          : UIColor(red: 0.04, green: 0.07, blue: 0.11, alpha: 0.92)
        if let scrimGrad = CGGradient(
          colorsSpace: CGColorSpaceCreateDeviceRGB(),
          colors: [scrimSolid.withAlphaComponent(0).cgColor, scrimSolid.cgColor] as CFArray,
          locations: [0.0, 0.72]
        ) {
          cg.drawLinearGradient(
            scrimGrad,
            start: CGPoint(x: 0, y: scrimRect.minY),
            end: CGPoint(x: 0, y: scrimRect.maxY),
            options: []
          )
        }

        let baseSize: CGFloat = trimmedCaption.count <= 6
          ? round(rect.width * 0.072)
          : (trimmedCaption.count <= 14 ? round(rect.width * 0.056) : round(rect.width * 0.044))
        let para = NSMutableParagraphStyle()
        para.alignment = .center
        para.lineBreakMode = .byTruncatingTail
        let textColor = isLightSurface
          ? UIColor(red: 0.07, green: 0.11, blue: 0.15, alpha: 1.0)
          : UIColor.white
        let captionAttrs: [NSAttributedString.Key: Any] = [
          .font: UIFont.systemFont(ofSize: baseSize, weight: .bold),
          .foregroundColor: textColor,
          .paragraphStyle: para,
        ]
        let padX: CGFloat = 24
        let maxTextW = rect.width - padX * 2
        let measured = (trimmedCaption as NSString).boundingRect(
          with: CGSize(width: maxTextW, height: scrimH * 0.72),
          options: [.usesLineFragmentOrigin, .usesFontLeading],
          attributes: captionAttrs,
          context: nil
        )
        let textY = rect.height - measured.height - 20
        (trimmedCaption as NSString).draw(
          with: CGRect(x: padX, y: textY, width: maxTextW, height: measured.height + 4),
          options: [.usesLineFragmentOrigin, .usesFontLeading],
          attributes: captionAttrs,
          context: nil
        )
      }
    }
    return image.cgImage
  }
}

// MARK: - Streaming GIF & MP4 Writers

public final class SignGIFStreamWriter {
  public let fileURL: URL
  private let destination: CGImageDestination
  private let frameProperties: CFDictionary
  public private(set) var frameCount: Int = 0

  public init(fileURL: URL, fps: Int, expectedFrameCount: Int) throws {
    self.fileURL = fileURL
    try? FileManager.default.removeItem(at: fileURL)
    guard let dest = CGImageDestinationCreateWithURL(
      fileURL as CFURL,
      UTType.gif.identifier as CFString,
      max(1, expectedFrameCount),
      nil
    ) else {
      throw SignExportError.writerInitFailed("CGImageDestination")
    }
    let gifProps: [CFString: Any] = [
      kCGImagePropertyGIFDictionary: [
        kCGImagePropertyGIFLoopCount: 0,
      ],
    ]
    CGImageDestinationSetProperties(dest, gifProps as CFDictionary)
    self.destination = dest
    let delay = 1.0 / Double(max(1, fps))
    self.frameProperties = [
      kCGImagePropertyGIFDictionary: [
        kCGImagePropertyGIFDelayTime: delay,
        kCGImagePropertyGIFUnclampedDelayTime: delay,
      ],
    ] as CFDictionary
  }

  public func append(frame: CGImage) {
    CGImageDestinationAddImage(destination, frame, frameProperties)
    frameCount += 1
  }

  public func finalize() throws -> Int64 {
    guard frameCount > 0, CGImageDestinationFinalize(destination) else {
      throw SignExportError.finalizeFailed("GIF finalize returned false")
    }
    let attrs = try FileManager.default.attributesOfItem(atPath: fileURL.path)
    return (attrs[.size] as? NSNumber)?.int64Value ?? 0
  }
}

public final class SignMP4StreamWriter {
  public let fileURL: URL
  private let writer: AVAssetWriter
  private let input: AVAssetWriterInput
  private let adaptor: AVAssetWriterInputPixelBufferAdaptor
  private let width: Int
  private let height: Int
  private let fps: Int32
  public private(set) var frameCount: Int = 0

  public init(fileURL: URL, size: CGSize, fps: Int) throws {
    self.fileURL = fileURL
    self.width = max(16, (Int(size.width) / 2) * 2)
    self.height = max(16, (Int(size.height) / 2) * 2)
    self.fps = Int32(max(1, fps))
    try? FileManager.default.removeItem(at: fileURL)

    let writer: AVAssetWriter
    do {
      writer = try AVAssetWriter(outputURL: fileURL, fileType: .mp4)
    } catch {
      throw SignExportError.writerInitFailed(error.localizedDescription)
    }
    writer.shouldOptimizeForNetworkUse = true

    let settings: [String: Any] = [
      AVVideoCodecKey: AVVideoCodecType.h264,
      AVVideoWidthKey: width,
      AVVideoHeightKey: height,
      AVVideoCompressionPropertiesKey: [
        AVVideoAverageBitRateKey: 1_800_000,
        AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
        AVVideoMaxKeyFrameIntervalKey: Int(self.fps),
      ],
    ]
    let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
    input.expectsMediaDataInRealTime = false

    let bufferAttrs: [String: Any] = [
      kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
      kCVPixelBufferWidthKey as String: width,
      kCVPixelBufferHeightKey as String: height,
      kCVPixelBufferCGImageCompatibilityKey as String: true,
      kCVPixelBufferCGBitmapContextCompatibilityKey as String: true,
    ]
    let adaptor = AVAssetWriterInputPixelBufferAdaptor(
      assetWriterInput: input,
      sourcePixelBufferAttributes: bufferAttrs
    )

    guard writer.canAdd(input) else {
      throw SignExportError.writerInitFailed("Cannot add video input")
    }
    writer.add(input)
    guard writer.startWriting() else {
      throw SignExportError.writerInitFailed(writer.error?.localizedDescription ?? "startWriting failed")
    }
    writer.startSession(atSourceTime: .zero)

    self.writer = writer
    self.input = input
    self.adaptor = adaptor
  }

  public func append(frame: CGImage) async throws {
    var waited = 0
    while !input.isReadyForMoreMediaData && waited < 200 {
      try Task.checkCancellation()
      try await Task.sleep(nanoseconds: 5_000_000)
      waited += 1
    }
    guard input.isReadyForMoreMediaData else { throw SignExportError.frameAppendFailed }

    var pixelBufferOut: CVPixelBuffer?
    let status: CVReturn
    if let pool = adaptor.pixelBufferPool {
      status = CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &pixelBufferOut)
    } else {
      status = CVPixelBufferCreate(
        kCFAllocatorDefault,
        width,
        height,
        kCVPixelFormatType_32BGRA,
        [
          kCVPixelBufferCGImageCompatibilityKey: true,
          kCVPixelBufferCGBitmapContextCompatibilityKey: true,
        ] as CFDictionary,
        &pixelBufferOut
      )
    }
    guard status == kCVReturnSuccess, let buffer = pixelBufferOut else {
      throw SignExportError.frameAppendFailed
    }

    CVPixelBufferLockBaseAddress(buffer, [])
    defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
    guard let baseAddress = CVPixelBufferGetBaseAddress(buffer) else {
      throw SignExportError.frameAppendFailed
    }
    let bitmapInfo = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
    guard let ctx = CGContext(
      data: baseAddress,
      width: width,
      height: height,
      bitsPerComponent: 8,
      bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
      space: CGColorSpaceCreateDeviceRGB(),
      bitmapInfo: bitmapInfo
    ) else {
      throw SignExportError.frameAppendFailed
    }
    ctx.draw(frame, in: CGRect(x: 0, y: 0, width: width, height: height))

    let pts = CMTime(value: CMTimeValue(frameCount), timescale: fps)
    guard adaptor.append(buffer, withPresentationTime: pts) else {
      throw SignExportError.frameAppendFailed
    }
    frameCount += 1
  }

  public func finalize() async throws -> Int64 {
    guard frameCount > 0 else {
      writer.cancelWriting()
      throw SignExportError.finalizeFailed("No frames written")
    }
    input.markAsFinished()
    await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
      writer.finishWriting { cont.resume() }
    }
    guard writer.status == .completed else {
      throw SignExportError.finalizeFailed(writer.error?.localizedDescription ?? "status=\(writer.status.rawValue)")
    }
    let attrs = try FileManager.default.attributesOfItem(atPath: fileURL.path)
    return (attrs[.size] as? NSNumber)?.int64Value ?? 0
  }

  public func cancel() {
    writer.cancelWriting()
    try? FileManager.default.removeItem(at: fileURL)
  }
}

// MARK: - File Naming, Cleanup & Photos Saving

public enum SignMediaExporter {
  public static var exportsDirectory: URL {
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent("OpenDeafExports", isDirectory: true)
    try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    return dir
  }

  public static func makeExportURL(caption: String, format: SignExportFormat) -> URL {
    let cleaned = caption
      .trimmingCharacters(in: .whitespacesAndNewlines)
      .replacingOccurrences(of: #"[/\\:*?"<>|\s]+"#, with: "_", options: .regularExpression)
    let stem = cleaned.isEmpty ? "OpenDeaf_Sign" : "OpenDeaf_\(String(cleaned.prefix(20)))"
    let stamp = Int(Date().timeIntervalSince1970)
    return exportsDirectory.appendingPathComponent("\(stem)_\(stamp).\(format.fileExtension)")
  }

  public static func cleanupOldExports(keepingLatest maxFiles: Int = 8) {
    let fm = FileManager.default
    guard let files = try? fm.contentsOfDirectory(
      at: exportsDirectory,
      includingPropertiesForKeys: [.contentModificationDateKey],
      options: .skipsHiddenFiles
    ), files.count > maxFiles else { return }
    let sorted = files.sorted { a, b in
      let da = (try? a.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
      let db = (try? b.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
      return da > db
    }
    for old in sorted.dropFirst(maxFiles) {
      try? fm.removeItem(at: old)
    }
  }

  /// Saves an animated `.gif` (preserving animation!) or `.mp4` directly to the user's Photos library.
  public static func saveToPhotos(fileURL: URL, format: SignExportFormat) async throws {
    let status = await PHPhotoLibrary.requestAuthorization(for: .addOnly)
    guard status == .authorized || status == .limited else {
      throw SignExportError.photosPermissionDenied
    }
    try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
      PHPhotoLibrary.shared().performChanges({
        let request = PHAssetCreationRequest.forAsset()
        let resourceType: PHAssetResourceType = format == .animatedGIF ? .photo : .video
        request.addResource(with: resourceType, fileURL: fileURL, options: nil)
      }) { success, error in
        if let error {
          cont.resume(throwing: error)
        } else if success {
          cont.resume()
        } else {
          cont.resume(throwing: SignExportError.finalizeFailed("Photos save failed"))
        }
      }
    }
  }
}
