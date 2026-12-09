import AVFoundation
import ImageIO
import SwiftUI
import UIKit

/// Native modal sheet to export the currently displayed 3D sign as a WhatsApp-ready looping GIF/MP4
/// or standalone Animated `.gif`, preview it inline, share to WhatsApp/Messages, or save to Photos.
struct SignExportSheet: View {
  @EnvironmentObject private var vm: AppViewModel
  @Environment(\.odTheme) private var theme
  @Environment(\.dismiss) private var dismiss

  @State private var format: SignExportFormat = .whatsappMP4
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

  @State private var exportTask: Task<Void, Never>?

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

          optionsCard

          actionButtons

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
      savedToPhotos = false
      photosError = nil
      startExport()
    }
    .onChange(of: includeCaption) { _, _ in
      savedToPhotos = false
      photosError = nil
      startExport()
    }
    .onChange(of: fitForWhatsAppGIF) { _, _ in
      savedToPhotos = false
      photosError = nil
      startExport()
    }
    .sheet(isPresented: $showShareSheet) {
      if let fileURL = result?.fileURL {
        ActivityShareSheet(items: [fileURL])
          .ignoresSafeArea()
      }
    }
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
          case .animatedGIF:
            AnimatedGIFPreviewView(url: result.fileURL)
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
          Text("Rendering 3D sign \(format.fileExtension.uppercased())…")
            .font(.system(size: 15, weight: .semibold))
            .foregroundStyle(theme.textPrimary)
          Text("Capturing crisp frames from the 3D avatar")
            .font(.system(size: 12))
            .foregroundStyle(theme.textSecondary)
        }
        .padding(24)
      }
    }
    .frame(height: 290)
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

  private var actionButtons: some View {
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
      Text(
        format == .whatsappMP4
          ? "WhatsApp tip: Pick WhatsApp from Share, tap the \"GIF\" toggle in the top-right corner before sending, then long-press the sent GIF → Star / Add to Favorites to save it permanently in WhatsApp."
          : "GIF tip: \"Save to Photos\" keeps the full looping animation in your Photos app, or share directly to WhatsApp, iMessage, Telegram, WeChat & AirDrop."
      )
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
        // Brief yield so the sheet settles its presentation animation before capturing Metal snapshots.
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

private struct AnimatedGIFPreviewView: UIViewRepresentable {
  let url: URL

  func makeUIView(context: Context) -> UIImageView {
    let view = UIImageView()
    view.contentMode = .scaleAspectFit
    view.clipsToBounds = true
    view.backgroundColor = .clear
    view.image = Self.decodeAnimatedGIF(url: url)
    return view
  }

  func updateUIView(_ uiView: UIImageView, context: Context) {
    uiView.image = Self.decodeAnimatedGIF(url: url)
  }

  private static func decodeAnimatedGIF(url: URL) -> UIImage? {
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
    let count = CGImageSourceGetCount(source)
    guard count > 0 else { return nil }
    var images = [UIImage]()
    images.reserveCapacity(count)
    var totalDuration: Double = 0
    for idx in 0..<count {
      guard let cg = CGImageSourceCreateImageAtIndex(source, idx, nil) else { continue }
      images.append(UIImage(cgImage: cg))
      if let props = CGImageSourceCopyPropertiesAtIndex(source, idx, nil) as? [CFString: Any],
         let gif = props[kCGImagePropertyGIFDictionary] as? [CFString: Any]
      {
        let delay = (gif[kCGImagePropertyGIFUnclampedDelayTime] as? Double)
          ?? (gif[kCGImagePropertyGIFDelayTime] as? Double)
          ?? (1.0 / 15.0)
        totalDuration += max(0.02, delay)
      } else {
        totalDuration += 1.0 / 15.0
      }
    }
    return UIImage.animatedImage(with: images, duration: max(0.2, totalDuration))
  }
}
