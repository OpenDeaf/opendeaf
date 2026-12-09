import AVFoundation
import ImageIO
import SwiftUI
import UIKit

/// Native modal sheet to export the currently displayed 3D sign as:
///   1) Native WhatsApp Animated Sticker (`512x512` Animated WebP < 500 KB -> 1-tap Add Pack to WhatsApp)
///   2) WhatsApp GIF / Loop Video (silent H.264 MP4)
///   3) Standalone Animated `.gif` (Photos, iMessage, Telegram, WeChat, AirDrop)
struct SignExportSheet: View {
  @EnvironmentObject private var vm: AppViewModel
  @Environment(\.odTheme) private var theme
  @Environment(\.dismiss) private var dismiss

  @State private var format: SignExportFormat = .whatsappSticker
  @State private var includeCaption = false
  @State private var fitForWhatsAppGIF = true

  @State private var isRendering = false
  @State private var renderProgress: Double = 0
  @State private var result: SignExportResult?
  @State private var errorMessage: String?

  @State private var showShareSheet = false
  @State private var isSavingPhotos = false
  @State private var savedToPhotos = false
  @State private var photosError: String?

  @State private var savedToStickerPack = false
  @State private var stickerStatusMessage: String?
  @State private var stickerErrorMessage: String?

  @State private var exportTask: Task<Void, Never>?

  private var stickerStore: WhatsAppStickerPackStore { vm.whatsappStickerStore }

  private var activeCaption: String {
    (vm.editedCaption ?? vm.displayCaption).trimmingCharacters(in: .whitespacesAndNewlines)
  }

  private var sourceDuration: Double {
    let bridgeDur = vm.stageExportBridge.currentDurationSeconds
    if bridgeDur > 0 { return bridgeDur }
    if let chunk = vm.activeMotionV3 {
      return Double(chunk.frameCount) / Double(MotionWireV3.fps)
    }
    return vm.activeClip?.durationSeconds ?? 0
  }

  private var needsWhatsAppFitToggle: Bool {
    format == .whatsappMP4 && (sourceDuration / max(0.25, vm.playbackSpeed.rawValue)) > 5.85
  }

  var body: some View {
    NavigationStack {
      ScrollView {
        VStack(spacing: 16) {
          formatPickerCard

          previewCard

          if format == .whatsappSticker {
            stickerActionsAndPackCard
          } else {
            optionsCard
            standardActionButtons
          }

          whatsappTipCard
        }
        .padding(.horizontal, 18)
        .padding(.top, 10)
        .padding(.bottom, 26)
      }
      .background(theme.canvas.ignoresSafeArea())
      .navigationTitle("Export Sign")
      .navigationBarTitleDisplayMode(.inline)
      .toolbar {
        ToolbarItem(placement: .topBarLeading) {
          if !activeCaption.isEmpty {
            Text(activeCaption)
              .font(.system(size: 13, weight: .semibold))
              .foregroundStyle(theme.neuralInk)
              .lineLimit(1)
              .padding(.horizontal, 10)
              .padding(.vertical, 4)
              .background(Capsule().fill(theme.neural.opacity(0.14)))
          }
        }
        ToolbarItem(placement: .topBarTrailing) {
          Button("Done") {
            exportTask?.cancel()
            dismiss()
          }
          .font(.system(size: 16, weight: .semibold))
          .foregroundStyle(theme.neuralInk)
        }
      }
    }
    .onAppear {
      startExport()
    }
    .onDisappear {
      exportTask?.cancel()
    }
    .onChange(of: format) { _, _ in
      resetFeedback()
      startExport()
    }
    .onChange(of: includeCaption) { _, _ in
      resetFeedback()
      startExport()
    }
    .onChange(of: fitForWhatsAppGIF) { _, _ in
      resetFeedback()
      startExport()
    }
    .sheet(isPresented: $showShareSheet) {
      if let fileURL = result?.fileURL {
        ActivityShareSheet(items: [fileURL])
          .ignoresSafeArea()
      }
    }
  }

  private func resetFeedback() {
    savedToPhotos = false
    photosError = nil
    savedToStickerPack = false
    stickerStatusMessage = nil
    stickerErrorMessage = nil
  }

  // MARK: - Sections

  private var formatPickerCard: some View {
    VStack(alignment: .leading, spacing: 8) {
      PillSegmentedControl(
        items: SignExportFormat.allCases,
        selection: format,
        tint: theme.neural,
        title: { $0.shortTitle },
        onSelect: { format = $0 }
      )
      Text(format.detailSubtitle)
        .font(OpenDeafType.monoSmall)
        .foregroundStyle(theme.textSecondary)
        .frame(maxWidth: .infinity, alignment: .center)
    }
    .glassCard(cornerRadius: 20, padding: 12)
  }

  private var previewCard: some View {
    let cardShape = RoundedRectangle(cornerRadius: 24, style: .continuous)
    return ZStack {
      cardShape.fill(theme.card)

      if let result, !isRendering {
        Group {
          switch result.format {
          case .whatsappMP4:
            LoopingVideoPreviewView(url: result.fileURL)
          case .animatedGIF, .whatsappSticker:
            AnimatedImagePreviewView(url: result.fileURL)
              .padding(result.format == .whatsappSticker ? 10 : 0)
          }
        }
        .clipShape(cardShape)
        .overlay(alignment: .bottomTrailing) {
          HStack(spacing: 6) {
            Text(result.format.fileExtension.uppercased())
              .font(.system(size: 11, weight: .bold, design: .monospaced))
            Text("·")
            Text(String(format: "%.1fs", result.durationSeconds))
              .font(OpenDeafType.monoSmall)
            Text("·")
            Text(result.formattedFileSize)
              .font(OpenDeafType.monoSmall)
          }
          .foregroundStyle(theme.textPrimary)
          .padding(.horizontal, 10)
          .padding(.vertical, 5)
          .background(Capsule().fill(.ultraThinMaterial))
          .overlay(Capsule().strokeBorder(theme.stroke, lineWidth: 0.75))
          .padding(12)
        }
      } else if let errorMessage, !isRendering {
        VStack(spacing: 12) {
          Image(systemName: "exclamationmark.triangle.fill")
            .font(.system(size: 30))
            .foregroundStyle(theme.amberInk)
          Text(errorMessage)
            .font(.system(size: 14, weight: .medium))
            .foregroundStyle(theme.textSecondary)
            .multilineTextAlignment(.center)
            .padding(.horizontal, 24)
          Button("Try Again") {
            startExport()
          }
          .font(.system(size: 14, weight: .semibold))
          .foregroundStyle(theme.neuralInk)
          .padding(.horizontal, 16)
          .padding(.vertical, 8)
          .background(Capsule().fill(theme.neural.opacity(0.16)))
        }
      } else {
        VStack(spacing: 14) {
          ZStack {
            Circle()
              .stroke(theme.stroke, lineWidth: 5)
              .frame(width: 64, height: 64)
            Circle()
              .trim(from: 0, to: max(0.05, renderProgress))
              .stroke(theme.neural, style: StrokeStyle(lineWidth: 5, lineCap: .round))
              .rotationEffect(.degrees(-90))
              .frame(width: 64, height: 64)
              .animation(.linear(duration: 0.08), value: renderProgress)
            Text("\(Int(round(renderProgress * 100)))%")
              .font(.system(size: 14, weight: .bold, design: .monospaced))
              .foregroundStyle(theme.textPrimary)
              .monospacedDigit()
          }
          Text(
            format == .whatsappSticker
              ? "Encoding 512×512 Animated Sticker…"
              : "Rendering 3D sign \(format.fileExtension.uppercased())…"
          )
          .font(.system(size: 15, weight: .semibold))
          .foregroundStyle(theme.textPrimary)
          Text("Capturing crisp frames from the 3D avatar")
            .font(.system(size: 12))
            .foregroundStyle(theme.textSecondary)
        }
        .padding(24)
      }
    }
    .frame(height: 270)
    .overlay(cardShape.strokeBorder(theme.stroke, lineWidth: 1))
  }

  private var optionsCard: some View {
    VStack(spacing: 10) {
      Toggle(isOn: $includeCaption) {
        VStack(alignment: .leading, spacing: 2) {
          Text("Include Caption Subtitle")
            .font(.system(size: 14, weight: .semibold))
            .foregroundStyle(theme.textPrimary)
          Text(activeCaption.isEmpty ? "No caption text" : "Shows \"\(activeCaption)\" on the card")
            .font(.system(size: 12))
            .foregroundStyle(theme.textSecondary)
            .lineLimit(1)
        }
      }
      .tint(theme.neural)
      .disabled(activeCaption.isEmpty)

      if needsWhatsAppFitToggle {
        Divider().overlay(theme.stroke)
        Toggle(isOn: $fitForWhatsAppGIF) {
          VStack(alignment: .leading, spacing: 2) {
            Text("Fit ≤ 6s for WhatsApp GIF Toggle")
              .font(.system(size: 14, weight: .semibold))
              .foregroundStyle(theme.textPrimary)
            Text("WhatsApp unlocks its looping GIF button for clips under 6s")
              .font(.system(size: 12))
              .foregroundStyle(theme.textSecondary)
          }
        }
        .tint(theme.neural)
      }
    }
    .glassCard(cornerRadius: 20, padding: 14)
  }

  private var stickerActionsAndPackCard: some View {
    VStack(spacing: 12) {
      // 1. Add current sign to local persistent sticker pack
      Button {
        addCurrentStickerToPack()
      } label: {
        HStack(spacing: 8) {
          Image(systemName: savedToStickerPack ? "checkmark.circle.fill" : "plus.circle.fill")
            .font(.system(size: 17, weight: .bold))
          Text(
            savedToStickerPack
              ? "Saved to Sticker Pack"
              : "Save \"\(activeCaption.isEmpty ? "Sign" : activeCaption)\" to Pack"
          )
          .font(.system(size: 16, weight: .bold))
          .lineLimit(1)
        }
        .foregroundStyle(Color.white)
        .frame(maxWidth: .infinity)
        .frame(height: 50)
        .background(
          RoundedRectangle(cornerRadius: 16, style: .continuous)
            .fill(
              savedToStickerPack
                ? Color.green
                : (result != nil && !isRendering ? theme.neural : theme.slate.opacity(0.45))
            )
        )
      }
      .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.97, haptic: nil))
      .disabled(result == nil || isRendering || savedToStickerPack)

      // 2. Persistent WhatsApp Sticker Pack tray (need >= 3 stickers for WhatsApp)
      WhatsAppStickerPackTrayView(
        store: stickerStore,
        onSendToWhatsApp: {
          sendStickerPackToWhatsApp()
        }
      )

      if let stickerStatusMessage {
        Text(stickerStatusMessage)
          .font(.system(size: 12.5, weight: .semibold))
          .foregroundStyle(Color.green)
          .multilineTextAlignment(.center)
      }
      if let stickerErrorMessage {
        Text(stickerErrorMessage)
          .font(.system(size: 12.5, weight: .medium))
          .foregroundStyle(theme.crimsonInk)
          .multilineTextAlignment(.center)
      }

      // Keep optional subtitle toggle right below pack card
      optionsCard
    }
  }

  private var standardActionButtons: some View {
    VStack(spacing: 10) {
      Button {
        OpenDeafHaptics.impact(.medium)
        showShareSheet = true
      } label: {
        HStack(spacing: 10) {
          Image(systemName: "square.and.arrow.up")
            .font(.system(size: 16, weight: .bold))
          Text(format == .whatsappMP4 ? "Share to WhatsApp / Apps" : "Share Animated GIF")
            .font(.system(size: 16, weight: .bold))
        }
        .foregroundStyle(Color.white)
        .frame(maxWidth: .infinity)
        .frame(height: 52)
        .background(
          RoundedRectangle(cornerRadius: 16, style: .continuous)
            .fill(result != nil && !isRendering ? theme.neural : theme.slate.opacity(0.45))
        )
      }
      .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.97, haptic: nil))
      .disabled(result == nil || isRendering)

      Button {
        saveCurrentExportToPhotos()
      } label: {
        HStack(spacing: 8) {
          if isSavingPhotos {
            ProgressView().controlSize(.small).tint(theme.neuralInk)
          } else {
            Image(systemName: savedToPhotos ? "checkmark.circle.fill" : "photo.on.rectangle.angled")
              .font(.system(size: 15, weight: .semibold))
          }
          Text(savedToPhotos ? "Saved to Photos" : "Save to Photos")
            .font(.system(size: 15, weight: .semibold))
        }
        .foregroundStyle(savedToPhotos ? Color.green : theme.textPrimary)
        .frame(maxWidth: .infinity)
        .frame(height: 48)
        .background(
          RoundedRectangle(cornerRadius: 16, style: .continuous)
            .fill(theme.card)
        )
        .overlay(
          RoundedRectangle(cornerRadius: 16, style: .continuous)
            .strokeBorder(savedToPhotos ? Color.green.opacity(0.55) : theme.stroke, lineWidth: 1)
        )
      }
      .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.97, haptic: nil))
      .disabled(result == nil || isRendering || isSavingPhotos)

      if let photosError {
        Text(photosError)
          .font(.system(size: 12, weight: .medium))
          .foregroundStyle(theme.crimsonInk)
          .multilineTextAlignment(.center)
      }
    }
  }

  private var whatsappTipCard: some View {
    HStack(alignment: .top, spacing: 10) {
      Image(systemName: "bubble.left.and.bubble.right.fill")
        .font(.system(size: 15, weight: .semibold))
        .foregroundStyle(theme.neuralInk)
        .padding(.top, 2)
      Text(tipText)
        .font(.system(size: 12.5, weight: .medium))
        .foregroundStyle(theme.textSecondary)
        .fixedSize(horizontal: false, vertical: true)
    }
    .padding(12)
    .frame(maxWidth: .infinity, alignment: .leading)
    .background(
      RoundedRectangle(cornerRadius: 16, style: .continuous)
        .fill(theme.neural.opacity(theme.isLight ? 0.08 : 0.12))
    )
    .overlay(
      RoundedRectangle(cornerRadius: 16, style: .continuous)
        .strokeBorder(theme.neural.opacity(0.24), lineWidth: 1)
    )
  }

  private var tipText: String {
    switch format {
    case .whatsappSticker:
      return "WhatsApp Sticker Pack: Save any 3+ signs (e.g. 食飯, 屋企, 多謝晒) into your pack, then tap \"Add Pack to WhatsApp\" — WhatsApp imports all of them straight into your native animated sticker keyboard!"
    case .whatsappMP4:
      return "WhatsApp tip: Pick WhatsApp from Share, tap the \"GIF\" toggle in the top-right corner before sending, then long-press the sent GIF → Star / Add to Favorites to save it permanently in WhatsApp."
    case .animatedGIF:
      return "GIF tip: \"Save to Photos\" keeps the full looping animation in your Photos app, or share directly to WhatsApp, iMessage, Telegram, WeChat & AirDrop."
    }
  }

  // MARK: - Actions

  private func startExport() {
    exportTask?.cancel()
    isRendering = true
    renderProgress = 0
    result = nil
    errorMessage = nil

    let options = SignExportOptions(
      format: format,
      caption: activeCaption,
      languageBadge: vm.signLanguage.nativeBadge,
      includeCaption: includeCaption,
      fitForWhatsAppGIF: fitForWhatsAppGIF,
      isLightSurface: theme.isLight,
      speed: vm.playbackSpeed
    )

    exportTask = Task { @MainActor in
      do {
        try await Task.sleep(nanoseconds: 120_000_000)
        let exported = try await vm.stageExportBridge.export(options: options) { progress in
          renderProgress = progress
        }
        guard !Task.isCancelled else { return }
        result = exported
        isRendering = false
        OpenDeafHaptics.selection()
      } catch {
        guard !Task.isCancelled else { return }
        isRendering = false
        errorMessage = error.localizedDescription
      }
    }
  }

  private func addCurrentStickerToPack() {
    guard let result, result.format == .whatsappSticker else { return }
    stickerErrorMessage = nil
    stickerStatusMessage = nil
    do {
      let data = try Data(contentsOf: result.fileURL)
      let saved = try stickerStore.addSticker(
        caption: activeCaption,
        webpData: data,
        durationSeconds: result.durationSeconds
      )
      savedToStickerPack = true
      OpenDeafHaptics.impact(.medium)
      if stickerStore.canSendToWhatsApp {
        stickerStatusMessage = "Added \(saved.emoji) \(saved.caption)! Ready to add pack to WhatsApp."
      } else {
        let need = WhatsAppStickerPackStore.minStickersForWhatsApp - stickerStore.stickers.count
        stickerStatusMessage = "Added \(saved.emoji) \(saved.caption)! Save \(need) more sign\(need == 1 ? "" : "s") to unlock WhatsApp Pack."
      }
    } catch {
      stickerErrorMessage = error.localizedDescription
    }
  }

  private func sendStickerPackToWhatsApp() {
    stickerErrorMessage = nil
    stickerStatusMessage = nil
    do {
      try stickerStore.sendPackToWhatsApp(packName: "OpenDeaf HKSL", publisher: "OpenDeaf")
      OpenDeafHaptics.impact(.medium)
      stickerStatusMessage = "Opening WhatsApp… tap Save to add your HKSL sticker pack!"
    } catch {
      stickerErrorMessage = error.localizedDescription
    }
  }

  private func saveCurrentExportToPhotos() {
    guard let result else { return }
    isSavingPhotos = true
    photosError = nil
    Task { @MainActor in
      do {
        try await SignMediaExporter.saveToPhotos(fileURL: result.fileURL, format: result.format)
        savedToPhotos = true
        isSavingPhotos = false
        OpenDeafHaptics.impact(.light)
      } catch {
        isSavingPhotos = false
        photosError = error.localizedDescription
      }
    }
  }
}

// MARK: - WhatsApp Sticker Pack Tray

private struct WhatsAppStickerPackTrayView: View {
  @ObservedObject var store: WhatsAppStickerPackStore
  @Environment(\.odTheme) private var theme
  let onSendToWhatsApp: () -> Void

  private let whatsappGreen = Color(red: 0.145, green: 0.788, blue: 0.408)

  var body: some View {
    VStack(alignment: .leading, spacing: 12) {
      HStack {
        Label("My WhatsApp Sticker Pack", systemImage: "face.smiling.inverse")
          .font(.system(size: 14, weight: .bold))
          .foregroundStyle(theme.textPrimary)
        Spacer()
        Text("\(store.stickers.count) / 30")
          .font(OpenDeafType.monoSmall)
          .foregroundStyle(store.canSendToWhatsApp ? whatsappGreen : theme.textSecondary)
          .padding(.horizontal, 8)
          .padding(.vertical, 3)
          .background(Capsule().fill((store.canSendToWhatsApp ? whatsappGreen : theme.slate).opacity(0.14)))
      }

      if store.stickers.isEmpty {
        Text("No stickers yet — tap \"Save to Pack\" above on any 3+ signs (e.g. 食飯, 屋企, 多謝晒) to create your personal animated WhatsApp sticker pack.")
          .font(.system(size: 12.5))
          .foregroundStyle(theme.textSecondary)
          .fixedSize(horizontal: false, vertical: true)
      } else {
        ScrollView(.horizontal, showsIndicators: false) {
          HStack(spacing: 10) {
            ForEach(store.stickers) { sticker in
              VStack(spacing: 4) {
                ZStack(alignment: .topTrailing) {
                  AnimatedImagePreviewView(url: store.fileURL(for: sticker))
                    .frame(width: 72, height: 72)
                    .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                    .overlay(
                      RoundedRectangle(cornerRadius: 14, style: .continuous)
                        .strokeBorder(theme.stroke, lineWidth: 1)
                    )
                  Button {
                    OpenDeafHaptics.selection()
                    store.removeSticker(id: sticker.id)
                  } label: {
                    Image(systemName: "xmark.circle.fill")
                      .font(.system(size: 16))
                      .foregroundStyle(theme.textSecondary, theme.card)
                  }
                  .offset(x: 5, y: -5)
                }
                Text("\(sticker.emoji) \(sticker.caption)")
                  .font(.system(size: 11, weight: .semibold))
                  .foregroundStyle(theme.textPrimary)
                  .lineLimit(1)
                  .frame(width: 76)
                Text(sticker.formattedSize)
                  .font(.system(size: 9.5, design: .monospaced))
                  .foregroundStyle(theme.textTertiary)
              }
            }
          }
          .padding(.top, 4)
          .padding(.horizontal, 2)
        }
      }

      Button {
        onSendToWhatsApp()
      } label: {
        HStack(spacing: 8) {
          Image(systemName: "paperplane.fill")
            .font(.system(size: 15, weight: .bold))
          Text(
            store.canSendToWhatsApp
              ? "Add Pack to WhatsApp (\(store.stickers.count) stickers)"
              : "Add to WhatsApp (Need \(max(0, 3 - store.stickers.count)) more)"
          )
          .font(.system(size: 15, weight: .bold))
        }
        .foregroundStyle(Color.white)
        .frame(maxWidth: .infinity)
        .frame(height: 48)
        .background(
          RoundedRectangle(cornerRadius: 14, style: .continuous)
            .fill(store.canSendToWhatsApp ? whatsappGreen : theme.slate.opacity(0.40))
        )
      }
      .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.97, haptic: nil))
      .disabled(!store.canSendToWhatsApp)
    }
    .glassCard(cornerRadius: 20, padding: 14)
  }
}

// MARK: - Native UIKit Previews & Share Sheet

private struct ActivityShareSheet: UIViewControllerRepresentable {
  let items: [Any]

  func makeUIViewController(context: Context) -> UIActivityViewController {
    UIActivityViewController(activityItems: items, applicationActivities: nil)
  }

  func updateUIViewController(_ uiViewController: UIActivityViewController, context: Context) {}
}

private struct LoopingVideoPreviewView: UIViewRepresentable {
  let url: URL

  final class PlayerHostView: UIView {
    override class var layerClass: AnyClass { AVPlayerLayer.self }
    var playerLayer: AVPlayerLayer { layer as! AVPlayerLayer }
    var queuePlayer: AVQueuePlayer?
    var looper: AVPlayerLooper?
    var currentURL: URL?

    func configure(url: URL) {
      guard currentURL != url else { return }
      currentURL = url
      queuePlayer?.pause()
      looper = nil
      let item = AVPlayerItem(url: url)
      let player = AVQueuePlayer()
      player.isMuted = true
      player.actionAtItemEnd = .none
      let looper = AVPlayerLooper(player: player, templateItem: item)
      playerLayer.player = player
      playerLayer.videoGravity = .resizeAspect
      self.queuePlayer = player
      self.looper = looper
      player.play()
    }

    deinit {
      queuePlayer?.pause()
    }
  }

  func makeUIView(context: Context) -> PlayerHostView {
    let view = PlayerHostView()
    view.backgroundColor = .clear
    view.configure(url: url)
    return view
  }

  func updateUIView(_ uiView: PlayerHostView, context: Context) {
    uiView.configure(url: url)
  }
}

/// Decodes and plays both Animated `.gif` and Animated `.webp` cleanly via iOS ImageIO (`CGImageSource`).
private struct AnimatedImagePreviewView: UIViewRepresentable {
  let url: URL

  func makeUIView(context: Context) -> UIImageView {
    let view = UIImageView()
    view.contentMode = .scaleAspectFit
    view.clipsToBounds = true
    view.backgroundColor = .clear
    view.image = Self.decodeAnimatedImage(url: url)
    return view
  }

  func updateUIView(_ uiView: UIImageView, context: Context) {
    uiView.image = Self.decodeAnimatedImage(url: url)
  }

  private static func decodeAnimatedImage(url: URL) -> UIImage? {
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
    let count = CGImageSourceGetCount(source)
    guard count > 0 else { return nil }
    var images = [UIImage]()
    images.reserveCapacity(count)
    var totalDuration: Double = 0
    for idx in 0..<count {
      guard let cg = CGImageSourceCreateImageAtIndex(source, idx, nil) else { continue }
      images.append(UIImage(cgImage: cg))
      if let props = CGImageSourceCopyPropertiesAtIndex(source, idx, nil) as? [CFString: Any] {
        let gif = props[kCGImagePropertyGIFDictionary] as? [CFString: Any]
        let webp = props[kCGImagePropertyWebPDictionary] as? [CFString: Any]
        let delay = (webp?[kCGImagePropertyWebPUnclampedDelayTime] as? Double)
          ?? (webp?[kCGImagePropertyWebPDelayTime] as? Double)
          ?? (gif?[kCGImagePropertyGIFUnclampedDelayTime] as? Double)
          ?? (gif?[kCGImagePropertyGIFDelayTime] as? Double)
          ?? (1.0 / 12.0)
        totalDuration += max(0.02, delay)
      } else {
        totalDuration += 1.0 / 12.0
      }
    }
    return UIImage.animatedImage(with: images, duration: max(0.2, totalDuration))
  }
}
