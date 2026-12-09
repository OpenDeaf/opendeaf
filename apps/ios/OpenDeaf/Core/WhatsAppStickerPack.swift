import CoreGraphics
import Foundation
import SwiftUI
import UIKit
import libwebp

// MARK: - WhatsApp Animated WebP Encoder (Google libwebp)

public enum WhatsAppStickerError: LocalizedError {
  case noFrames
  case encoderInitFailed
  case frameEncodingFailed
  case sizeBudgetExceeded(Int)
  case packTooSmall(Int)
  case packFull(Int)
  case invalidStickerData(String)
  case whatsappNotInstalled

  public var errorDescription: String? {
    switch self {
    case .noFrames:
      return "No frames captured for animated sticker."
    case .encoderInitFailed:
      return "Could not initialize libwebp animated sticker encoder."
    case .frameEncodingFailed:
      return "Failed while encoding an animated WebP sticker frame."
    case .sizeBudgetExceeded(let bytes):
      return "Sticker exceeded WhatsApp's 500 KB limit (\(bytes / 1024) KB)."
    case .packTooSmall(let count):
      return "WhatsApp requires at least 3 stickers in a pack (currently \(count)/3)."
    case .packFull(let maxCount):
      return "A WhatsApp sticker pack can hold at most \(maxCount) stickers."
    case .invalidStickerData(let msg):
      return "Sticker pack validation failed: \(msg)"
    case .whatsappNotInstalled:
      return "WhatsApp is not installed on this iPhone (or could not be opened)."
    }
  }
}

public enum AnimatedWebPEncoder {
  /// WhatsApp enforces 512x512 px and <= 500 KB (500,000 bytes) per animated sticker.
  public static let stickerDimension = 512
  public static let whatsappMaxBytes = 490_000
  public static let whatsappMaxDurationMs = 9_900

  /// Encodes `512x512` RGBA frames into a looping Animated WebP strictly under WhatsApp's 500 KB limit,
  /// automatically adapting quality and temporal stride if a long sentence exceeds the byte budget.
  public static func encode(
    frames: [CGImage],
    fps: Int,
    maxBytes: Int = whatsappMaxBytes
  ) throws -> Data {
    guard !frames.isEmpty else { throw WhatsAppStickerError.noFrames }

    let clampedFps = max(4, min(24, fps))
    let attempts: [(quality: Float, stride: Int)] = [
      (72, 1),
      (56, 1),
      (42, 1),
      (30, 1),
      (48, 2),
      (34, 2),
      (22, 2),
      (24, 3),
    ]

    var lastSize = 0
    for (quality, stride) in attempts {
      var sampled = [CGImage]()
      sampled.reserveCapacity((frames.count + stride - 1) / stride)
      for idx in Swift.stride(from: 0, to: frames.count, by: stride) {
        sampled.append(frames[idx])
      }
      guard !sampled.isEmpty else { continue }
      let frameDelayMs = max(16, Int(round(Double(stride) * 1000.0 / Double(clampedFps))))
      let data = try encodeSinglePass(frames: sampled, frameDelayMs: frameDelayMs, quality: quality)
      lastSize = data.count
      if data.count <= maxBytes {
        return data
      }
    }
    throw WhatsAppStickerError.sizeBudgetExceeded(lastSize)
  }

  private static func encodeSinglePass(
    frames: [CGImage],
    frameDelayMs: Int,
    quality: Float
  ) throws -> Data {
    let width = Int32(stickerDimension)
    let height = Int32(stickerDimension)

    var encOptions = WebPAnimEncoderOptions()
    guard WebPAnimEncoderOptionsInitInternal(&encOptions, WEBP_MUX_ABI_VERSION) != 0 else {
      throw WhatsAppStickerError.encoderInitFailed
    }
    encOptions.anim_params.loop_count = 0  // Infinite loop
    encOptions.anim_params.bgcolor = 0     // Transparent background
    encOptions.allow_mixed = 1             // Let libwebp pick lossy/lossless optimally per frame
    encOptions.minimize_size = 0           // Fast encoding on iPhone (< 0.5s)
    encOptions.kmin = 1
    encOptions.kmax = 8

    guard let encoder = WebPAnimEncoderNewInternal(width, height, &encOptions, WEBP_MUX_ABI_VERSION) else {
      throw WhatsAppStickerError.encoderInitFailed
    }
    defer { WebPAnimEncoderDelete(encoder) }

    var config = WebPConfig()
    guard WebPConfigInitInternal(&config, WEBP_PRESET_PICTURE, quality, WEBP_ENCODER_ABI_VERSION) != 0 else {
      throw WhatsAppStickerError.encoderInitFailed
    }
    config.lossless = 0
    config.quality = quality
    config.alpha_quality = Int32(min(90, max(50, Int(quality + 10))))
    config.method = 2  // Fast + solid compression on mobile ARM64

    let bytesPerRow = Int(width) * 4
    var rgbaBuffer = [UInt8](repeating: 0, count: Int(height) * bytesPerRow)
    let colorSpace = CGColorSpaceCreateDeviceRGB()
    let bitmapInfo = CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.premultipliedLast.rawValue

    var timestampMs: Int32 = 0
    for cgFrame in frames {
      // Respect WhatsApp's hard <= 10s total animation limit.
      if Int(timestampMs) + frameDelayMs > whatsappMaxDurationMs {
        break
      }
      rgbaBuffer.withUnsafeMutableBytes { rawBuf in
        guard let base = rawBuf.baseAddress else { return }
        memset(base, 0, rawBuf.count)
        if let ctx = CGContext(
          data: base,
          width: Int(width),
          height: Int(height),
          bitsPerComponent: 8,
          bytesPerRow: bytesPerRow,
          space: colorSpace,
          bitmapInfo: bitmapInfo
        ) {
          ctx.draw(cgFrame, in: CGRect(x: 0, y: 0, width: Int(width), height: Int(height)))
        }
      }

      var picture = WebPPicture()
      guard WebPPictureInitInternal(&picture, WEBP_ENCODER_ABI_VERSION) != 0 else {
        throw WhatsAppStickerError.frameEncodingFailed
      }
      picture.width = width
      picture.height = height
      picture.use_argb = 1
      defer { WebPPictureFree(&picture) }

      let imported = rgbaBuffer.withUnsafeBufferPointer { buf -> Int32 in
        guard let base = buf.baseAddress else { return 0 }
        return WebPPictureImportRGBA(&picture, base, Int32(bytesPerRow))
      }
      guard imported != 0 else {
        throw WhatsAppStickerError.frameEncodingFailed
      }
      guard WebPAnimEncoderAdd(encoder, &picture, timestampMs, &config) != 0 else {
        throw WhatsAppStickerError.frameEncodingFailed
      }
      timestampMs += Int32(frameDelayMs)
    }

    // Flush final frame duration by adding a NULL frame at total duration timestamp.
    guard timestampMs > 0, WebPAnimEncoderAdd(encoder, nil, timestampMs, nil) != 0 else {
      throw WhatsAppStickerError.frameEncodingFailed
    }

    var webpData = WebPData()
    WebPDataInit(&webpData)
    defer { WebPDataClear(&webpData) }
    guard WebPAnimEncoderAssemble(encoder, &webpData) != 0, let bytes = webpData.bytes, webpData.size > 0 else {
      throw WhatsAppStickerError.frameEncodingFailed
    }
    return Data(bytes: bytes, count: webpData.size)
  }
}

// MARK: - Tray Icon (96x96 PNG < 50 KB)

public enum WhatsAppStickerTrayIcon {
  public static func makeTrayPNG() -> Data {
    let size = CGSize(width: 96, height: 96)
    let fmt = UIGraphicsImageRendererFormat()
    fmt.scale = 1.0
    fmt.opaque = false
    let renderer = UIGraphicsImageRenderer(size: size, format: fmt)
    let img = renderer.image { ctx in
      let cg = ctx.cgContext
      let rect = CGRect(origin: .zero, size: size)
      cg.clear(rect)

      let circleRect = rect.insetBy(dx: 6, dy: 6)
      let bgPath = UIBezierPath(roundedRect: circleRect, cornerRadius: 24)
      UIColor(red: 0.04, green: 0.14, blue: 0.18, alpha: 1.0).setFill()
      bgPath.fill()

      UIColor(red: 0.18, green: 0.83, blue: 0.75, alpha: 0.9).setStroke()
      bgPath.lineWidth = 3
      bgPath.stroke()

      // Stylized OpenDeaf 4-finger wave emblem inside tray badge.
      let bars: [(CGFloat, CGFloat, CGFloat, CGFloat, CGFloat)] = [
        (29, 54, 8, 22, -0.10),
        (41, 47, 9, 32, -0.03),
        (54, 46, 9, 33, 0.04),
        (66, 52, 8, 22, 0.12),
      ]
      UIColor(red: 0.25, green: 0.88, blue: 0.79, alpha: 1.0).setFill()
      for (cx, cy, w, h, angle) in bars {
        cg.saveGState()
        cg.translateBy(x: cx, y: cy)
        cg.rotate(by: angle)
        let pill = UIBezierPath(roundedRect: CGRect(x: -w / 2, y: -h / 2, width: w, height: h), cornerRadius: w / 2)
        pill.fill()
        cg.restoreGState()
      }
    }
    return img.pngData() ?? Data()
  }
}

// MARK: - Persistent Family Sticker Pack Store & WhatsApp Handoff

public struct SavedSignSticker: Codable, Identifiable, Equatable, Sendable {
  public let id: UUID
  public let caption: String
  public let emoji: String
  public let fileName: String
  public let fileSizeBytes: Int
  public let durationSeconds: Double
  public let createdAt: Date

  public var formattedSize: String {
    ByteCountFormatter.string(fromByteCount: Int64(fileSizeBytes), countStyle: .file)
  }
}

@MainActor
public final class WhatsAppStickerPackStore: ObservableObject {
  public static let minStickersForWhatsApp = 3
  public static let maxStickersPerPack = 30
  public static let whatsappPasteboardType = "net.whatsapp.third-party.sticker-pack"
  public static let whatsappURL = URL(string: "whatsapp://stickerPack")!

  @Published public private(set) var stickers: [SavedSignSticker] = []

  private let directoryURL: URL
  private let indexURL: URL

  public init(directoryURL: URL? = nil) {
    let base: URL
    if let directoryURL {
      base = directoryURL
    } else {
      let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
        ?? FileManager.default.temporaryDirectory
      base = appSupport.appendingPathComponent("OpenDeafWhatsAppStickers", isDirectory: true)
    }
    self.directoryURL = base
    self.indexURL = base.appendingPathComponent("pack_index.json")
    try? FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
    load()
  }

  public var canSendToWhatsApp: Bool {
    stickers.count >= Self.minStickersForWhatsApp && stickers.count <= Self.maxStickersPerPack
  }

  public var isWhatsAppInstalled: Bool {
    UIApplication.shared.canOpenURL(Self.whatsappURL)
  }

  public func fileURL(for sticker: SavedSignSticker) -> URL {
    directoryURL.appendingPathComponent(sticker.fileName)
  }

  public static func suggestedEmoji(for caption: String) -> String {
    let c = caption.trimmingCharacters(in: .whitespacesAndNewlines)
    let rules: [(String, String)] = [
      ("食飯", "🍚"), ("吃飯", "🍚"), ("飯", "🍚"), ("食", "🍽️"),
      ("飲水", "💧"), ("水", "💧"), ("飲茶", "🍵"), ("茶", "🍵"), ("飲", "🥤"),
      ("屋企", "🏠"), ("家", "🏠"),
      ("食藥", "💊"), ("藥", "💊"), ("醫院", "🏥"), ("醫生", "👨‍⚕️"),
      ("早晨", "☀️"), ("早安", "☀️"), ("早唞", "🌙"), ("晚安", "🌙"), ("瞓覺", "😴"),
      ("多謝", "🙏"), ("謝謝", "🙏"), ("唔該", "🙏"),
      ("爸爸", "👨"), ("媽媽", "👩"),
      ("開心", "😊"), ("你好", "👋"), ("再見", "👋"), ("拜拜", "👋"),
      ("豆腐花", "🍮"), ("好", "👍"), ("小心", "⚠️"),
    ]
    for (kw, emoji) in rules where c.contains(kw) {
      return emoji
    }
    return "🤟"
  }

  @discardableResult
  public func addSticker(
    caption: String,
    webpData: Data,
    durationSeconds: Double
  ) throws -> SavedSignSticker {
    guard stickers.count < Self.maxStickersPerPack else {
      throw WhatsAppStickerError.packFull(Self.maxStickersPerPack)
    }
    guard webpData.count <= 500_000 else {
      throw WhatsAppStickerError.sizeBudgetExceeded(webpData.count)
    }
    let id = UUID()
    let fileName = "sticker_\(id.uuidString).webp"
    let dest = directoryURL.appendingPathComponent(fileName)
    try webpData.write(to: dest, options: .atomic)

    let displayCaption = caption.trimmingCharacters(in: .whitespacesAndNewlines)
    let item = SavedSignSticker(
      id: id,
      caption: displayCaption.isEmpty ? "HKSL Sign" : displayCaption,
      emoji: Self.suggestedEmoji(for: displayCaption),
      fileName: fileName,
      fileSizeBytes: webpData.count,
      durationSeconds: durationSeconds,
      createdAt: Date()
    )
    stickers.insert(item, at: 0)
    persist()
    return item
  }

  public func removeSticker(id: UUID) {
    if let idx = stickers.firstIndex(where: { $0.id == id }) {
      let item = stickers.remove(at: idx)
      try? FileManager.default.removeItem(at: fileURL(for: item))
      persist()
    }
  }

  public func buildWhatsAppPayload(
    packIdentifier: String = "com.opendeaf.hksl.family.animated.v1",
    packName: String = "OpenDeaf HKSL",
    publisher: String = "OpenDeaf"
  ) throws -> Data {
    guard stickers.count >= Self.minStickersForWhatsApp else {
      throw WhatsAppStickerError.packTooSmall(stickers.count)
    }
    guard stickers.count <= Self.maxStickersPerPack else {
      throw WhatsAppStickerError.packFull(Self.maxStickersPerPack)
    }
    let trayPNG = WhatsAppStickerTrayIcon.makeTrayPNG()
    guard !trayPNG.isEmpty && trayPNG.count < 50_000 else {
      throw WhatsAppStickerError.invalidStickerData("Tray PNG invalid or >= 50 KB")
    }

    var stickerObjects = [[String: Any]]()
    stickerObjects.reserveCapacity(stickers.count)
    for item in stickers {
      let url = fileURL(for: item)
      let data = try Data(contentsOf: url)
      guard data.count <= 500_000 else {
        throw WhatsAppStickerError.sizeBudgetExceeded(data.count)
      }
      stickerObjects.append([
        "image_data": data.base64EncodedString(),
        "emojis": [item.emoji],
        "accessibility_text": item.caption,
      ])
    }

    let payload: [String: Any] = [
      "ios_app_store_link": "",
      "android_play_store_link": "",
      "identifier": packIdentifier,
      "name": packName,
      "publisher": publisher,
      "tray_image": trayPNG.base64EncodedString(),
      "animated_sticker_pack": true,
      "stickers": stickerObjects,
    ]
    return try JSONSerialization.data(withJSONObject: payload, options: [])
  }

  public func sendPackToWhatsApp(
    packName: String = "OpenDeaf HKSL",
    publisher: String = "OpenDeaf"
  ) throws {
    let jsonData = try buildWhatsAppPayload(packName: packName, publisher: publisher)
    guard isWhatsAppInstalled else {
      throw WhatsAppStickerError.whatsappNotInstalled
    }
    let pasteboard = UIPasteboard.general
    pasteboard.setItems(
      [[Self.whatsappPasteboardType: jsonData]],
      options: [
        .localOnly: true,
        .expirationDate: Date(timeIntervalSinceNow: 60),
      ]
    )
    UIApplication.shared.open(Self.whatsappURL, options: [:], completionHandler: nil)
  }

  private func load() {
    guard let data = try? Data(contentsOf: indexURL),
          let decoded = try? JSONDecoder().decode([SavedSignSticker].self, from: data)
    else { return }
    stickers = decoded.filter { FileManager.default.fileExists(atPath: fileURL(for: $0).path) }
  }

  private func persist() {
    guard let data = try? JSONEncoder().encode(stickers) else { return }
    try? data.write(to: indexURL, options: .atomic)
  }
}
