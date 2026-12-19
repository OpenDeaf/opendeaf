import SwiftUI
import UIKit

/// Single-screen, frontier-AI-lab-grade OpenDeaf experience:
/// Ultra-minimal floating top bar (`Menu` · `Model Switcher` · `Settings`),
/// full-bleed hero 3D VRM signer stage with frosted caption overlay,
/// slim 1-line playback micro-controls, 1-tap Cantonese quick chips,
/// and an always-visible floating bottom composer dock.
struct SignStageView: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme

    private enum ActiveSheet: Identifiable {
        case tools
        case modelPicker
        case settings
        case documentTranslator
        case studio
        case exportSign
        case developerLab

        var id: Int {
            switch self {
            case .tools: return 0
            case .modelPicker: return 1
            case .settings: return 2
            case .documentTranslator: return 3
            case .studio: return 4
            case .exportSign: return 5
            case .developerLab: return 6
            }
        }
    }

    @State private var activeSheet: ActiveSheet?
    @State private var showCamera = false
    @State private var showGiantCaption = false
    @State private var composerText = ""
    @FocusState private var composerFocused: Bool

    private var showQuickChips: Bool {
        !composerFocused && composerText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && !vm.isRecordingMic
    }

    private var showPlaybackBar: Bool {
        vm.hasPlayableMotion && !composerFocused
    }

    var body: some View {
        VStack(spacing: 10) {
            MinimalTopBar(
                onOpenTools: {
                    composerFocused = false
                    OpenDeafHaptics.impact(.light)
                    activeSheet = .tools
                },
                onOpenModelPicker: {
                    composerFocused = false
                    OpenDeafHaptics.selection()
                    activeSheet = .modelPicker
                },
                onOpenSettings: {
                    composerFocused = false
                    OpenDeafHaptics.impact(.light)
                    activeSheet = .settings
                }
            )

            HeroStageCard(
                showGiantCaption: $showGiantCaption,
                onTapLanguageBadge: {
                    composerFocused = false
                    OpenDeafHaptics.selection()
                    activeSheet = .modelPicker
                }
            )
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .layoutPriority(1)
            .onTapGesture {
                if composerFocused { composerFocused = false }
            }

            if vm.showsCriticalDetailsNotice {
                CriticalDetailsFootnote()
                    .transition(.opacity.combined(with: .scale(scale: 0.96)))
            }

            if showPlaybackBar {
                SlimPlaybackPill(
                    onExport: {
                        OpenDeafHaptics.selection()
                        activeSheet = .exportSign
                    }
                )
                .transition(.move(edge: .bottom).combined(with: .opacity))
            }

            if showQuickChips {
                QuickPhraseChipsRow()
                    .padding(.horizontal, -OpenDeafLayout.gutter)
                    .transition(.opacity.combined(with: .move(edge: .bottom)))
            }

            FrontierComposerDock(
                text: $composerText,
                isFocused: $composerFocused,
                onSubmit: submitComposer,
                onOpenDocument: {
                    composerFocused = false
                    activeSheet = .documentTranslator
                },
                onOpenCamera: {
                    composerFocused = false
                    showCamera = true
                },
                onOpenStudio: {
                    composerFocused = false
                    activeSheet = .studio
                }
            )
        }
        .padding(.horizontal, OpenDeafLayout.gutter)
        .padding(.top, 4)
        .padding(.bottom, 8)
        .frame(maxWidth: OpenDeafLayout.contentMaxWidth)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .animation(.spring(response: 0.34, dampingFraction: 0.86), value: showPlaybackBar)
        .animation(.spring(response: 0.32, dampingFraction: 0.88), value: showQuickChips)
        .animation(.easeInOut(duration: 0.22), value: vm.showsCriticalDetailsNotice)
        .fullScreenCover(isPresented: $showGiantCaption) {
            GiantCaptionView(caption: vm.activeCaptionText, tier: vm.selectedTier)
                .odPresentationChrome(theme)
        }
        .fullScreenCover(isPresented: $showCamera) {
            CameraModalContainer(onClose: { showCamera = false })
                .environmentObject(vm)
                .odPresentationChrome(theme)
        }
        .sheet(item: $activeSheet) { sheet in
            switch sheet {
            case .tools:
                ToolsDrawerSheet(
                    onOpenDocument: { openAfterDismiss(.documentTranslator) },
                    onOpenCamera: {
                        activeSheet = nil
                        DispatchQueue.main.asyncAfter(deadline: .now() + 0.28) {
                            showCamera = true
                        }
                    },
                    onOpenStudio: { openAfterDismiss(.studio) },
                    onOpenSettings: { openAfterDismiss(.settings) },
                    onOpenDeveloperLab: { openAfterDismiss(.developerLab) }
                )
                .environmentObject(vm)
                .odPresentationChrome(theme)
                .presentationDetents([.fraction(0.62), .large])
                .presentationDragIndicator(.visible)
                .presentationCornerRadius(28)

            case .modelPicker:
                ModelPickerSheet()
                    .environmentObject(vm)
                    .odPresentationChrome(theme)
                    .presentationDetents([.fraction(0.56), .large])
                    .presentationDragIndicator(.visible)
                    .presentationCornerRadius(28)

            case .settings:
                NavigationStack {
                    SettingsSheetView(onOpenDeveloperLab: {
                        openAfterDismiss(.developerLab)
                    })
                    .navigationTitle("Settings")
                    .navigationBarTitleDisplayMode(.inline)
                    .toolbar {
                        ToolbarItem(placement: .topBarTrailing) {
                            Button("Done") { activeSheet = nil }
                                .font(.system(size: 16, weight: .semibold))
                                .foregroundStyle(theme.neuralInk)
                        }
                    }
                }
                .environmentObject(vm)
                .odPresentationChrome(theme)
                .presentationDetents([.large])
                .presentationDragIndicator(.visible)
                .presentationCornerRadius(28)

            case .documentTranslator:
                DocumentTranslatorSheet()
                    .environmentObject(vm)
                    .odPresentationChrome(theme)
                    .presentationDetents([.large])
                    .presentationDragIndicator(.visible)
                    .presentationCornerRadius(28)

            case .studio:
                NavigationStack {
                    PersonalStudioView()
                        .background(theme.canvas.ignoresSafeArea())
                        .navigationBarTitleDisplayMode(.inline)
                        .toolbar {
                            ToolbarItem(placement: .topBarTrailing) {
                                Button("Done") { activeSheet = nil }
                                    .font(.system(size: 16, weight: .semibold))
                                    .foregroundStyle(theme.neuralInk)
                            }
                        }
                }
                .environmentObject(vm)
                .odPresentationChrome(theme)
                .presentationDetents([.large])
                .presentationDragIndicator(.visible)
                .presentationCornerRadius(28)

            case .exportSign:
                SignExportSheet()
                    .environmentObject(vm)
                    .odPresentationChrome(theme)
                    .presentationDetents([.large])
                    .presentationDragIndicator(.visible)
                    .presentationCornerRadius(28)

            case .developerLab:
                DeveloperLabSheet(onDismissAll: { activeSheet = nil })
                    .environmentObject(vm)
                    .odPresentationChrome(theme)
                    .presentationDetents([.large])
                    .presentationDragIndicator(.visible)
                    .presentationCornerRadius(28)
            }
        }
        .onChange(of: vm.inputText) { _, newValue in
            if activeSheet == .studio && !newValue.isEmpty {
                activeSheet = nil
            }
        }
    }

    private func submitComposer() {
        let trimmed = composerText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        OpenDeafHaptics.impact(.medium)
        composerFocused = false
        composerText = ""
        vm.submitPhrase(trimmed)
    }

    private func openAfterDismiss(_ next: ActiveSheet) {
        activeSheet = nil
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.28) {
            activeSheet = next
        }
    }
}

// MARK: - Minimal Floating Top Bar

private struct MinimalTopBar: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme

    var onOpenTools: () -> Void
    var onOpenModelPicker: () -> Void
    var onOpenSettings: () -> Void

    var body: some View {
        HStack(spacing: 10) {
            GlassIconButton(
                systemName: "line.3.horizontal",
                size: 40,
                accessibilityLabel: "Open tools and menu",
                action: onOpenTools
            )

            Spacer(minLength: 4)

            ModelSwitcherPill(action: onOpenModelPicker)

            Spacer(minLength: 4)

            GlassIconButton(
                systemName: "gearshape",
                size: 40,
                accessibilityLabel: "Open settings",
                action: onOpenSettings
            )
        }
        .frame(height: 44)
    }
}

/// ChatGPT / Claude-style model switcher pill centered in the top bar.
private struct ModelSwitcherPill: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    var action: () -> Void

    private var isOnDevice: Bool {
        vm.activeEngineMode == .onDevice
    }

    private var modelTitle: String {
        if isOnDevice {
            return "OpenDeaf 0.8B"
        }
        if vm.isUsingOfflineMotionV3 && vm.health.condition != .online {
            return "OpenDeaf 0.8B"
        }
        return "OpenDeaf 35B Pro"
    }

    private var dotColor: Color {
        if isOnDevice {
            return vm.offlineBundleManager.canSynthesizeOffline ? theme.personal : theme.amber
        }
        switch vm.health.condition {
        case .online: return theme.personal
        case .degraded: return theme.amber
        case .offline: return vm.offlineBundleManager.canSynthesizeOffline ? theme.personal : theme.textTertiary
        }
    }

    private var shouldPulse: Bool {
        !isOnDevice && vm.health.condition == .online
    }

    var body: some View {
        Button(action: action) {
            HStack(spacing: 7) {
                PulseStatusDot(color: dotColor, isActive: shouldPulse, size: 7)
                    .frame(width: 14, height: 14)

                Text(modelTitle)
                    .font(.system(size: 15, weight: .semibold))
                    .foregroundStyle(theme.textPrimary)
                    .lineLimit(1)
                    .contentTransition(.opacity)

                Image(systemName: "chevron.down")
                    .font(.system(size: 10, weight: .bold))
                    .foregroundStyle(theme.textTertiary)
            }
            .padding(.leading, 12)
            .padding(.trailing, 13)
            .frame(height: 38)
            .background {
                Capsule().fill(.ultraThinMaterial)
                Capsule().fill(theme.card.opacity(theme.isLight ? 0.88 : 0.72))
            }
            .overlay(Capsule().strokeBorder(theme.stroke.opacity(theme.isLight ? 0.95 : 0.85), lineWidth: 0.75))
            .shadow(color: theme.shadow.opacity(0.65), radius: 10, y: 4)
        }
        .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.96, haptic: nil))
        .accessibilityLabel("Active model \(modelTitle)")
        .accessibilityHint("Switch between On-Device 0.8B and Spark 35B Pro")
    }
}

// MARK: - Full-Bleed Hero 3D Signer Stage

private struct HeroStageCard: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    @Binding var showGiantCaption: Bool
    var onTapLanguageBadge: () -> Void

    private var showStrictGuardrailWall: Bool {
        vm.strictGuardrailEnabled && vm.selectedTier == .blockedHighStakes && !vm.isMotionV3Preview
    }

    var body: some View {
        let shape = RoundedRectangle(cornerRadius: 28, style: .continuous)

        ZStack {
            shape.fill(showStrictGuardrailWall ? guardrailSurface : theme.card)

            if !showStrictGuardrailWall {
                StudioStageBackdrop(isLight: theme.isLight, accentColor: theme.neural)
                    .clipShape(shape)
                    .animation(.easeInOut(duration: 0.4), value: theme.isLight)
            }

            Group {
                if showStrictGuardrailWall {
                    SafetyGuardrailCard()
                        .transition(.identity)
                } else {
                    playerLayer
                        .transition(.opacity)
                }
            }
            .clipShape(shape)
        }
        .overlay {
            shape.strokeBorder(
                showStrictGuardrailWall
                    ? theme.crimson.opacity(0.85)
                    : theme.stroke.opacity(theme.isLight ? 0.85 : 0.75),
                lineWidth: showStrictGuardrailWall ? 1.5 : 0.75
            )
        }
        .overlay(alignment: .topLeading) {
            topLeadingOverlay.padding(12)
        }
        .overlay(alignment: .topTrailing) {
            topTrailingOverlay.padding(12)
        }
        .shadow(color: theme.shadow, radius: 22, y: 10)
        .animation(.easeInOut(duration: 0.25), value: showStrictGuardrailWall)
    }

    private var guardrailSurface: Color {
        theme.isLight ? Color(hex: 0xFFF1F3) : Color(hex: 0x1A0B12)
    }

    @ViewBuilder
    private var topLeadingOverlay: some View {
        if showStrictGuardrailWall {
            EmptyView()
        } else {
            HStack(spacing: 6) {
                if let labTitle = vm.activeDiagnosticFixture?.shortTitle ?? vm.activeBridgeSampleName {
                    HStack(spacing: 6) {
                        Image(systemName: "cube.transparent")
                            .font(.system(size: 10, weight: .bold))
                            .foregroundStyle(theme.neuralInk)
                        Text("Lab · \(labTitle)")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(theme.textPrimary)
                            .lineLimit(1)
                        Button {
                            OpenDeafHaptics.selection()
                            vm.selectDiagnosticFixture(nil)
                        } label: {
                            Image(systemName: "xmark.circle.fill")
                                .font(.system(size: 13))
                                .foregroundStyle(theme.textTertiary)
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel("Exit lab preview")
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .background(Capsule().fill(.ultraThinMaterial))
                    .overlay(Capsule().strokeBorder(theme.neural.opacity(0.45), lineWidth: 0.75))
                } else if vm.signLanguage != .hksl {
                    Button(action: onTapLanguageBadge) {
                        Text(vm.signLanguage.nativeBadge)
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(theme.textSecondary)
                            .padding(.horizontal, 10)
                            .padding(.vertical, 5)
                            .background(Capsule().fill(.ultraThinMaterial))
                            .overlay(Capsule().strokeBorder(theme.strokeStrong.opacity(0.55), lineWidth: 0.75))
                    }
                    .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.94, haptic: nil))
                    .accessibilityLabel("Sign language \(vm.signLanguage.displayName)")
                }

                if vm.isGeneratingNeural {
                    HStack(spacing: 6) {
                        ProgressView()
                            .controlSize(.mini)
                            .tint(theme.neural)
                        Text("Signing…")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(theme.textPrimary)
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .background(Capsule().fill(.ultraThinMaterial))
                    .overlay(Capsule().strokeBorder(theme.neural.opacity(0.35), lineWidth: 0.75))
                    .transition(.opacity.combined(with: .scale(scale: 0.94)))
                }
            }
            .animation(.spring(response: 0.32, dampingFraction: 0.85), value: vm.isGeneratingNeural)
        }
    }

    private var topTrailingOverlay: some View {
        HStack(spacing: 6) {
            if vm.isMotionV3Preview && vm.activeMotionV3 != nil {
                Button {
                    OpenDeafHaptics.selection()
                    vm.toggleStageCameraAngle()
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: "rotate.3d")
                            .font(.system(size: 11, weight: .semibold))
                        Text(abs(vm.stageCameraYawDegrees) < 1 ? "0°" : "45°")
                            .font(.system(size: 11, weight: .semibold, design: .monospaced))
                    }
                    .foregroundStyle(theme.neuralInk)
                    .padding(.horizontal, 9)
                    .frame(height: 36)
                    .background(Capsule().fill(.ultraThinMaterial))
                    .overlay(Capsule().strokeBorder(theme.neural.opacity(0.45), lineWidth: 0.75))
                }
                .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.92, haptic: nil))
                .accessibilityLabel("Toggle 3D camera angle")
            }

            if !vm.activeCaptionText.isEmpty || showStrictGuardrailWall {
                GlassIconButton(
                    systemName: "arrow.up.left.and.arrow.down.right",
                    size: 36,
                    accessibilityLabel: "Expand fullscreen caption"
                ) {
                    showGiantCaption = true
                }
            }
        }
    }

    private var playerLayer: some View {
        let generation = vm.activeMotionV3?.generation ?? vm.playbackGeneration
        return ZStack(alignment: .bottom) {
            VRMAvatarStageView(
                clip: vm.activeClip,
                motion: vm.activeMotionV3,
                isPlaying: $vm.isPlaying,
                speed: vm.playbackSpeed,
                progress: $vm.playbackProgress,
                isLightSurface: theme.isLight,
                customVrmURL: vm.customVrmURL,
                cameraYawDegrees: vm.stageCameraYawDegrees,
                loopMotionV3: vm.isMotionV3Preview,
                exportBridge: vm.stageExportBridge,
                onReady: vm.playbackReady(generation:),
                onFinish: { generation, reason in
                    if reason == .displayedEnd {
                        vm.playbackDisplayedEnd(generation: generation)
                    } else {
                        vm.finishPlayback(generation: generation, reason: reason)
                    }
                }
            )

            // Bottom subtle legibility gradient + floating frosted caption pill.
            LinearGradient(
                colors: [
                    Color.clear,
                    (theme.isLight ? Color(hex: 0xD8DFE9) : Color(hex: 0x06080E)).opacity(0.55)
                ],
                startPoint: .top,
                endPoint: .bottom
            )
            .frame(height: 110)
            .allowsHitTesting(false)

            StageCaptionOverlay(
                caption: vm.activeCaptionText,
                isPlaying: vm.isPlaying && vm.hasPlayableMotion,
                progress: vm.playbackProgress,
                onExpand: {
                    guard !vm.activeCaptionText.isEmpty else { return }
                    OpenDeafHaptics.impact(.light)
                    showGiantCaption = true
                }
            )
            .padding(.horizontal, 12)
            .padding(.bottom, 12)
        }
        .onDisappear {
            if let generation { vm.finishPlayback(generation: generation, reason: .stageDetached) }
        }
    }
}

/// Floating frosted-glass caption pill at the bottom of the 3D stage.
/// Highlights signed progress smoothly while playing; displays a calm welcome prompt when idle.
private struct StageCaptionOverlay: View {
    var caption: String
    var isPlaying: Bool
    var progress: Double
    var onExpand: () -> Void
    @Environment(\.odTheme) private var theme

    var body: some View {
        if caption.isEmpty {
            VStack(spacing: 2) {
                Text("輸入或講出廣東話，即時 3D 手語")
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundStyle(theme.textPrimary)
                Text("Type or speak Cantonese to sign in 3D")
                    .font(.system(size: 12, weight: .regular))
                    .foregroundStyle(theme.textSecondary)
            }
            .multilineTextAlignment(.center)
            .padding(.horizontal, 18)
            .padding(.vertical, 10)
            .background {
                Capsule().fill(.ultraThinMaterial)
                Capsule().fill(theme.card.opacity(theme.isLight ? 0.72 : 0.44))
            }
            .overlay(Capsule().strokeBorder(theme.stroke.opacity(theme.isLight ? 0.75 : 0.65), lineWidth: 0.75))
            .shadow(color: theme.shadow.opacity(0.45), radius: 12, y: 4)
            .transition(.opacity.combined(with: .scale(scale: 0.97)))
            .accessibilityLabel("Type or speak Cantonese to sign in 3D")
        } else {
            Button(action: onExpand) {
                HighlightedCaptionText(
                    text: caption,
                    progress: progress,
                    isActive: isPlaying
                )
                .font(.system(size: 20, weight: .semibold))
                .multilineTextAlignment(.center)
                .lineLimit(3)
                .minimumScaleFactor(0.76)
                .padding(.horizontal, 18)
                .padding(.vertical, 11)
                .frame(maxWidth: .infinity)
                .background {
                    RoundedRectangle(cornerRadius: 20, style: .continuous).fill(.ultraThinMaterial)
                    RoundedRectangle(cornerRadius: 20, style: .continuous)
                        .fill(theme.card.opacity(theme.isLight ? 0.78 : 0.56))
                }
                .overlay(
                    RoundedRectangle(cornerRadius: 20, style: .continuous)
                        .strokeBorder(theme.stroke.opacity(theme.isLight ? 0.75 : 0.7), lineWidth: 0.75)
                )
                .shadow(color: theme.shadow.opacity(0.45), radius: 12, y: 4)
            }
            .buttonStyle(.plain)
            .contentTransition(.opacity)
            .accessibilityLabel("Current phrase: \(caption)")
            .accessibilityHint("Double tap to view fullscreen caption")
        }
    }
}

/// Smoothly highlights characters across a phrase in sync with 3D signing playback progress.
private struct HighlightedCaptionText: View {
    var text: String
    var progress: Double
    var isActive: Bool
    @Environment(\.odTheme) private var theme

    var body: some View {
        Text(attributedCaption)
    }

    private var attributedCaption: AttributedString {
        var attributed = AttributedString(text)
        attributed.foregroundColor = theme.textPrimary
        guard isActive, !text.isEmpty else { return attributed }

        let clamped = min(1, max(0, progress))
        let total = text.count
        guard total > 1 else { return attributed }

        let activeEnd = max(1, min(total, Int(ceil(Double(total) * max(0.06, clamped)))))
        let split = attributed.index(attributed.startIndex, offsetByCharacters: activeEnd)
        if split < attributed.endIndex {
            attributed[split..<attributed.endIndex].foregroundColor = theme.textPrimary.opacity(0.5)
        }
        return attributed
    }
}

/// Calm photographic cyclorama studio backdrop tuned for crisp finger and palm silhouettes.
private struct StudioStageBackdrop: View {
    let isLight: Bool
    let accentColor: Color

    var body: some View {
        GeometryReader { proxy in
            let maxDim = max(proxy.size.width, proxy.size.height)
            ZStack {
                LinearGradient(
                    colors: isLight
                        ? [Color(hex: 0xF3F2EF), Color(hex: 0xE8E7E3), Color(hex: 0xDEDDD8)]
                        : [Color(hex: 0x161A24), Color(hex: 0x10131B), Color(hex: 0x0A0C12)],
                    startPoint: .top,
                    endPoint: .bottom
                )

                RadialGradient(
                    colors: isLight
                        ? [Color.white.opacity(0.72), Color(hex: 0xE6E5E0).opacity(0.18), .clear]
                        : [Color(hex: 0x242C40).opacity(0.68), Color(hex: 0x141926).opacity(0.28), .clear],
                    center: UnitPoint(x: 0.5, y: 0.38),
                    startRadius: 12,
                    endRadius: maxDim * 0.62
                )

                RadialGradient(
                    colors: [accentColor.opacity(isLight ? 0.04 : 0.08), .clear],
                    center: UnitPoint(x: 0.5, y: 0.90),
                    startRadius: 0,
                    endRadius: maxDim * 0.54
                )

                RadialGradient(
                    colors: [.clear, Color.black.opacity(isLight ? 0.05 : 0.34)],
                    center: UnitPoint(x: 0.5, y: 0.45),
                    startRadius: maxDim * 0.32,
                    endRadius: maxDim * 0.78
                )
            }
        }
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }
}

// MARK: - Subtle Unobtrusive Critical Details Footnote (Non-Blocking Default)

private struct CriticalDetailsFootnote: View {
    @Environment(\.odTheme) private var theme

    var body: some View {
        HStack(spacing: 6) {
            Image(systemName: "info.circle.fill")
                .font(.system(size: 11, weight: .semibold))
                .foregroundStyle(theme.amberInk)
            Text("Verify critical details in writing")
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(theme.amberInk)
                .lineLimit(1)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 5)
        .background(Capsule().fill(theme.amber.opacity(theme.isLight ? 0.11 : 0.13)))
        .overlay(Capsule().strokeBorder(theme.amber.opacity(0.3), lineWidth: 0.75))
        .accessibilityElement(children: .combine)
        .accessibilityLabel("Verify critical details in writing")
    }
}

// MARK: - Slim 1-Line Floating Playback Micro-Controls (44pt)

private struct SlimPlaybackPill: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    var onExport: () -> Void

    var body: some View {
        let accent = theme.isLight ? theme.textPrimary : theme.neural
        let canExport = !vm.isGeneratingNeural && vm.hasPlayableMotion

        HStack(spacing: 8) {
            Button {
                OpenDeafHaptics.impact(.light)
                vm.togglePlayback()
            } label: {
                Image(systemName: vm.isPlaying ? "pause.fill" : "play.fill")
                    .font(.system(size: 13, weight: .bold))
                    .foregroundStyle(theme.inverseText)
                    .contentTransition(.symbolEffect(.replace))
                    .frame(width: 32, height: 32)
                    .background(Circle().fill(accent))
            }
            .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.9, haptic: nil))
            .accessibilityLabel(vm.isPlaying ? "Pause" : "Play")

            TimelineScrubber(progress: $vm.playbackProgress, tint: theme.neural)

            Button {
                OpenDeafHaptics.impact(.light)
                vm.replayCurrentClip()
            } label: {
                Image(systemName: "gobackward")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(theme.textSecondary)
                    .frame(width: 30, height: 30)
                    .contentShape(Circle())
            }
            .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.9, haptic: nil))
            .accessibilityLabel("Replay")

            Button {
                OpenDeafHaptics.selection()
                withAnimation(.spring(response: 0.25, dampingFraction: 0.8)) {
                    vm.cyclePlaybackSpeed()
                }
            } label: {
                Text(vm.playbackSpeed.label)
                    .font(.system(size: 12, weight: .semibold, design: .rounded))
                    .monospacedDigit()
                    .contentTransition(.numericText())
                    .foregroundStyle(theme.textPrimary)
                    .padding(.horizontal, 9)
                    .frame(height: 28)
                    .background(Capsule().fill(theme.cardRaised))
                    .overlay(Capsule().strokeBorder(theme.stroke, lineWidth: 0.75))
            }
            .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.92, haptic: nil))
            .accessibilityLabel("Playback speed \(vm.playbackSpeed.label)")
            .accessibilityHint("Tap to cycle speed")

            Button(action: onExport) {
                Image(systemName: "square.and.arrow.up")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(canExport ? theme.textPrimary : theme.textTertiary)
                    .frame(width: 30, height: 30)
                    .contentShape(Circle())
            }
            .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.9, haptic: nil))
            .disabled(!canExport)
            .accessibilityLabel("Export or share sign")
        }
        .padding(.leading, 6)
        .padding(.trailing, 8)
        .frame(height: 44)
        .background {
            Capsule().fill(.ultraThinMaterial)
            Capsule().fill(theme.card.opacity(theme.isLight ? 0.92 : 0.82))
        }
        .overlay(Capsule().strokeBorder(theme.stroke, lineWidth: 0.75))
        .shadow(color: theme.shadow.opacity(0.6), radius: 12, y: 4)
    }
}

// MARK: - Smart Quick-Tap Chips (1 Compact Horizontal Row)

private struct QuickPhraseChipsRow: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme

    var body: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 8) {
                ForEach(Array(AppViewModel.quickFamilyPhrases.enumerated()), id: \.offset) { _, item in
                    let isActive = vm.activeCaptionText == item.phrase
                    Button {
                        OpenDeafHaptics.selection()
                        withAnimation(.spring(response: 0.34, dampingFraction: 0.85)) {
                            vm.applyQuickPhrase(item.phrase, language: item.lang, script: item.script)
                        }
                    } label: {
                        Text(item.title)
                            .font(.system(size: 13.5, weight: .medium))
                            .foregroundStyle(isActive ? theme.neuralInk : theme.textSecondary)
                            .lineLimit(1)
                            .padding(.horizontal, 13)
                            .frame(height: 34)
                            .background {
                                Capsule().fill(
                                    isActive
                                        ? theme.neural.opacity(theme.isLight ? 0.12 : 0.16)
                                        : theme.card.opacity(theme.isLight ? 0.95 : 0.85)
                                )
                            }
                            .overlay {
                                Capsule().strokeBorder(
                                    isActive ? theme.neural.opacity(0.55) : theme.stroke,
                                    lineWidth: isActive ? 1 : 0.75
                                )
                            }
                    }
                    .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.94, haptic: nil))
                    .accessibilityLabel("Sign \(item.title)")
                }
            }
            .padding(.horizontal, OpenDeafLayout.gutter)
        }
        .mask(
            LinearGradient(
                stops: [
                    .init(color: .black, location: 0.0),
                    .init(color: .black, location: 0.91),
                    .init(color: .clear, location: 1.0),
                ],
                startPoint: .leading,
                endPoint: .trailing
            )
        )
        .frame(height: 34)
    }
}

// MARK: - Frontier AI Bottom Composer Dock

private struct FrontierComposerDock: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme

    @Binding var text: String
    var isFocused: FocusState<Bool>.Binding
    var onSubmit: () -> Void
    var onOpenDocument: () -> Void
    var onOpenCamera: () -> Void
    var onOpenStudio: () -> Void

    private var hasText: Bool {
        !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    var body: some View {
        HStack(alignment: .bottom, spacing: 8) {
            Menu {
                Button(action: onOpenDocument) {
                    Label("Translate Document / PDF", systemImage: "doc.text.viewfinder")
                }
                Button(action: onOpenCamera) {
                    Label("Camera Sign Capture", systemImage: "camera.viewfinder")
                }
                Button(action: onOpenStudio) {
                    Label("Saved Phrases (\(vm.phrases.count))", systemImage: "bookmark.fill")
                }
                if !vm.activeCaptionText.isEmpty {
                    Divider()
                    Button(role: .destructive) {
                        OpenDeafHaptics.impact(.light)
                        vm.clearStage()
                    } label: {
                        Label("Clear Stage", systemImage: "xmark.circle")
                    }
                }
            } label: {
                Image(systemName: "plus")
                    .font(.system(size: 16, weight: .semibold))
                    .foregroundStyle(theme.textSecondary)
                    .frame(width: 36, height: 36)
                    .background(Circle().fill(theme.cardRaised))
                    .overlay(Circle().strokeBorder(theme.stroke, lineWidth: 0.75))
            }
            .accessibilityLabel("Attach document or open tools")

            Group {
                if vm.isRecordingMic {
                    HStack(spacing: 8) {
                        PulseStatusDot(color: theme.crimson, isActive: true, size: 7)
                            .frame(width: 14, height: 14)
                        AudioWaveformView(level: vm.micAudioLevel, active: true, tint: theme.crimson, barCount: 20)
                            .frame(height: 20)
                        Text("Listening…")
                            .font(.system(size: 14, weight: .medium))
                            .foregroundStyle(theme.crimsonInk)
                            .lineLimit(1)
                    }
                    .frame(maxWidth: .infinity, minHeight: 36, alignment: .leading)
                    .transition(.opacity)
                } else {
                    TextField(
                        "",
                        text: $text,
                        prompt: Text("輸入廣東話或文字…")
                            .foregroundStyle(theme.isLight ? Color(hex: 0x8A909E) : Color(hex: 0x838C9E)),
                        axis: .vertical
                    )
                        .font(.system(size: 16, weight: .regular))
                        .foregroundStyle(theme.textPrimary)
                        .lineLimit(1...3)
                        .focused(isFocused)
                        .submitLabel(.send)
                        .onSubmit(onSubmit)
                        .onChange(of: text) { _, newValue in
                            // Support single-tap Return submit on multi-line axis:.vertical TextField.
                            if newValue.contains("\n") {
                                let cleaned = newValue.replacingOccurrences(of: "\n", with: "")
                                text = cleaned
                                if !cleaned.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                                    onSubmit()
                                }
                            }
                        }
                        .padding(.vertical, 6)
                        .frame(minHeight: 36)
                        .accessibilityLabel("Message to sign in 3D")
                        .transition(.opacity)
                }
            }

            trailingActionButton
        }
        .padding(.leading, 8)
        .padding(.trailing, 8)
        .padding(.vertical, 7)
        .background {
            RoundedRectangle(cornerRadius: 26, style: .continuous).fill(.ultraThinMaterial)
            RoundedRectangle(cornerRadius: 26, style: .continuous)
                .fill(theme.card.opacity(theme.isLight ? 0.96 : 0.88))
        }
        .overlay {
            RoundedRectangle(cornerRadius: 26, style: .continuous)
                .strokeBorder(
                    vm.isRecordingMic
                        ? theme.crimson.opacity(0.6)
                        : (isFocused.wrappedValue ? theme.neural.opacity(0.55) : theme.strokeStrong.opacity(0.7)),
                    lineWidth: (isFocused.wrappedValue || vm.isRecordingMic) ? 1.2 : 0.75
                )
        }
        .shadow(color: theme.shadow.opacity(0.8), radius: 16, y: 6)
        .animation(.spring(response: 0.28, dampingFraction: 0.84), value: hasText)
        .animation(.spring(response: 0.28, dampingFraction: 0.84), value: vm.isRecordingMic)
    }

    @ViewBuilder
    private var trailingActionButton: some View {
        if vm.isRecordingMic {
            Button {
                OpenDeafHaptics.impact(.medium)
                vm.toggleMic()
            } label: {
                Image(systemName: "stop.fill")
                    .font(.system(size: 14, weight: .bold))
                    .foregroundStyle(Color.white)
                    .frame(width: 36, height: 36)
                    .background(Circle().fill(theme.crimson))
                    .shadow(color: theme.crimson.opacity(0.45), radius: 8)
            }
            .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.9, haptic: nil))
            .accessibilityLabel("Stop voice input")
            .transition(.scale.combined(with: .opacity))
        } else if hasText {
            Button(action: onSubmit) {
                Image(systemName: "arrow.up")
                    .font(.system(size: 16, weight: .bold))
                    .foregroundStyle(theme.inverseText)
                    .frame(width: 36, height: 36)
                    .background(Circle().fill(theme.isLight ? theme.textPrimary : theme.neural))
                    .shadow(color: theme.neural.opacity(theme.isLight ? 0.12 : 0.4), radius: 8)
            }
            .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.9, haptic: nil))
            .accessibilityLabel("Sign phrase")
            .transition(.scale.combined(with: .opacity))
        } else {
            Button {
                isFocused.wrappedValue = false
                OpenDeafHaptics.impact(.medium)
                vm.toggleMic()
            } label: {
                Image(systemName: "mic.fill")
                    .font(.system(size: 16, weight: .semibold))
                    .foregroundStyle(theme.inverseText)
                    .frame(width: 36, height: 36)
                    .background(Circle().fill(theme.isLight ? theme.textPrimary : theme.neural))
                    .shadow(color: theme.neural.opacity(theme.isLight ? 0.12 : 0.35), radius: 8)
            }
            .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.9, haptic: nil))
            .accessibilityLabel("Start Cantonese voice input")
            .transition(.scale.combined(with: .opacity))
        }
    }
}

// MARK: - Model & Engine Picker Sheet (ChatGPT / Claude Style)

private struct ModelPickerSheet: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    @Environment(\.dismiss) private var dismiss

    @State private var editingURL = false
    @State private var draftURL = ""
    @FocusState private var urlFocused: Bool

    private var manager: OfflineBundleManager { vm.offlineBundleManager }
    private var primaryLanguages: [SignLanguage] { [.hksl, .csl, .asl] }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    onDeviceCard
                    sparkProCard

                    VStack(alignment: .leading, spacing: 8) {
                        Text("Sign Language")
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(theme.textSecondary)
                            .padding(.leading, 4)
                        PillSegmentedControl(
                            items: primaryLanguages,
                            selection: primaryLanguages.contains(vm.signLanguage) ? vm.signLanguage : .hksl,
                            tint: theme.neural,
                            title: { $0.nativeBadge },
                            onSelect: { vm.selectSignLanguage($0) }
                        )
                    }
                    .padding(.top, 4)
                }
                .padding(.horizontal, 18)
                .padding(.top, 8)
                .padding(.bottom, 24)
            }
            .background(theme.canvas.ignoresSafeArea())
            .navigationTitle("Model & Engine")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") { dismiss() }
                        .font(.system(size: 16, weight: .semibold))
                        .foregroundStyle(theme.neuralInk)
                }
            }
        }
        .onAppear {
            draftURL = vm.serverURL
            if !manager.offlineModeEnabled {
                vm.refreshHealth()
            }
        }
    }

    private var onDeviceCard: some View {
        let isSelected = vm.activeEngineMode == .onDevice
        let isReady = manager.canSynthesizeOffline
        let accent = isSelected ? theme.personal : theme.stroke

        return VStack(alignment: .leading, spacing: 12) {
            Button {
                OpenDeafHaptics.selection()
                vm.selectOnDeviceEngine()
            } label: {
                HStack(alignment: .top, spacing: 12) {
                    ZStack {
                        RoundedRectangle(cornerRadius: 12, style: .continuous)
                            .fill(theme.personal.opacity(theme.isLight ? 0.12 : 0.16))
                            .frame(width: 42, height: 42)
                        Image(systemName: "cpu")
                            .font(.system(size: 18, weight: .semibold))
                            .foregroundStyle(theme.personalInk)
                    }

                    VStack(alignment: .leading, spacing: 3) {
                        HStack(spacing: 6) {
                            Text("OpenDeaf 0.8B")
                                .font(.system(size: 16, weight: .bold))
                                .foregroundStyle(theme.textPrimary)
                                .lineLimit(1)
                                .minimumScaleFactor(0.85)
                            Text("On-Device")
                                .font(.system(size: 11, weight: .semibold))
                                .foregroundStyle(theme.personalInk)
                                .lineLimit(1)
                                .fixedSize()
                                .padding(.horizontal, 7)
                                .padding(.vertical, 2)
                                .background(Capsule().fill(theme.personal.opacity(0.14)))
                        }
                        Text("Offline · Instant · Private")
                            .font(.system(size: 13, weight: .medium))
                            .foregroundStyle(theme.textSecondary)
                    }

                    Spacer(minLength: 4)

                    selectionCheck(isSelected: isSelected, tint: theme.personal)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            HStack(spacing: 8) {
                Circle()
                    .fill(isReady ? theme.personal : theme.amber)
                    .frame(width: 7, height: 7)
                Text(onDeviceStatusLine)
                    .font(.system(size: 12.5, weight: .medium))
                    .foregroundStyle(theme.textSecondary)
                    .lineLimit(1)

                Spacer(minLength: 4)

                if isReady && !manager.coreMLState.isReady {
                    Button {
                        OpenDeafHaptics.impact(.light)
                        Task { await manager.loadActiveBundleCoreMLModels() }
                    } label: {
                        HStack(spacing: 4) {
                            if manager.isBusy {
                                ProgressView().controlSize(.mini)
                            }
                            Text(manager.isBusy ? "Loading…" : "Load ANE")
                                .font(.system(size: 12, weight: .semibold))
                        }
                        .foregroundStyle(theme.personalInk)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(Capsule().fill(theme.personal.opacity(0.14)))
                    }
                    .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.94, haptic: nil))
                    .disabled(manager.isBusy)
                } else if !isReady {
                    Button {
                        OpenDeafHaptics.selection()
                        manager.scanInstalledBundles()
                    } label: {
                        Text("Scan Files")
                            .font(.system(size: 12, weight: .semibold))
                            .foregroundStyle(theme.textPrimary)
                            .padding(.horizontal, 10)
                            .padding(.vertical, 5)
                            .background(Capsule().fill(theme.cardRaised))
                            .overlay(Capsule().strokeBorder(theme.stroke, lineWidth: 0.75))
                    }
                    .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.94, haptic: nil))
                }
            }
        }
        .padding(16)
        .background(RoundedRectangle(cornerRadius: 20, style: .continuous).fill(theme.card))
        .overlay(
            RoundedRectangle(cornerRadius: 20, style: .continuous)
                .strokeBorder(isSelected ? accent.opacity(0.75) : theme.stroke, lineWidth: isSelected ? 1.5 : 0.75)
        )
    }

    private var onDeviceStatusLine: String {
        if let bundle = manager.activeBundle, bundle.isVerified {
            let mb = bundle.totalBundleMb.map { String(format: "%.0f MB", $0) } ?? ""
            if manager.coreMLState.isReady {
                return mb.isEmpty ? "Ready · Apple Neural Engine" : "Ready · \(mb) · ANE"
            }
            return mb.isEmpty ? "Verified bundle installed" : "Verified · \(mb) · Tap Load"
        }
        return "No .opendeaf bundle installed yet"
    }

    private var sparkProCard: some View {
        let isSelected = vm.activeEngineMode == .sparkPro
        let condition = vm.health.condition
        let accent = isSelected ? theme.neural : theme.stroke

        return VStack(alignment: .leading, spacing: 12) {
            Button {
                OpenDeafHaptics.selection()
                vm.selectSparkProEngine()
            } label: {
                HStack(alignment: .top, spacing: 12) {
                    ZStack {
                        RoundedRectangle(cornerRadius: 12, style: .continuous)
                            .fill(theme.neural.opacity(theme.isLight ? 0.12 : 0.16))
                            .frame(width: 42, height: 42)
                        Image(systemName: "sparkles")
                            .font(.system(size: 18, weight: .semibold))
                            .foregroundStyle(theme.neuralInk)
                    }

                    VStack(alignment: .leading, spacing: 3) {
                        HStack(spacing: 6) {
                            Text("OpenDeaf 35B-A3B")
                                .font(.system(size: 16, weight: .bold))
                                .foregroundStyle(theme.textPrimary)
                                .lineLimit(1)
                                .minimumScaleFactor(0.85)
                            Text("Spark Pro")
                                .font(.system(size: 11, weight: .semibold))
                                .foregroundStyle(theme.neuralInk)
                                .lineLimit(1)
                                .fixedSize()
                                .padding(.horizontal, 7)
                                .padding(.vertical, 2)
                                .background(Capsule().fill(theme.neural.opacity(0.14)))
                        }
                        Text("Flagship · Live Bridge")
                            .font(.system(size: 13, weight: .medium))
                            .foregroundStyle(theme.textSecondary)
                    }

                    Spacer(minLength: 4)

                    selectionCheck(isSelected: isSelected, tint: theme.neural)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            HStack(spacing: 8) {
                PulseStatusDot(
                    color: theme.color(for: condition),
                    isActive: condition == .online,
                    size: 7
                )
                .frame(width: 14, height: 14)

                VStack(alignment: .leading, spacing: 1) {
                    Text(sparkStatusText)
                        .font(.system(size: 12.5, weight: .semibold))
                        .foregroundStyle(theme.textPrimary)
                    Text(vm.serverURL)
                        .font(.system(size: 11.5, weight: .regular, design: .monospaced))
                        .foregroundStyle(theme.textTertiary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                }

                Spacer(minLength: 4)

                Button {
                    OpenDeafHaptics.selection()
                    withAnimation(.spring(response: 0.3, dampingFraction: 0.85)) {
                        editingURL.toggle()
                        if editingURL { draftURL = vm.serverURL }
                    }
                } label: {
                    Text(editingURL ? "Cancel" : "Edit")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(theme.neuralInk)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(Capsule().fill(theme.neural.opacity(0.12)))
                }
                .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.94, haptic: nil))
            }

            if editingURL {
                VStack(spacing: 8) {
                    HStack(spacing: 8) {
                        TextField("http://127.0.0.1:8731", text: $draftURL)
                            .font(.system(size: 13, weight: .medium, design: .monospaced))
                            .foregroundStyle(theme.textPrimary)
                            .keyboardType(.URL)
                            .textInputAutocapitalization(.never)
                            .autocorrectionDisabled()
                            .submitLabel(.go)
                            .focused($urlFocused)
                            .onSubmit(connectDraftURL)
                            .padding(.horizontal, 12)
                            .frame(height: 40)
                            .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(theme.cardRaised))
                            .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous).strokeBorder(theme.stroke, lineWidth: 0.75))

                        Button(action: connectDraftURL) {
                            Text("Connect")
                                .font(.system(size: 13, weight: .semibold))
                                .foregroundStyle(theme.inverseText)
                                .padding(.horizontal, 14)
                                .frame(height: 40)
                                .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(theme.isLight ? theme.textPrimary : theme.neural))
                        }
                        .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.95, haptic: .medium))
                    }

                    HStack(spacing: 8) {
                        presetChip(label: "Localhost", url: "http://127.0.0.1:8731")
                        presetChip(label: "LAN Bridge", url: "http://opendeaf-bridge.local:8731")
                        Spacer()
                    }
                }
                .transition(.opacity.combined(with: .move(edge: .top)))
            }
        }
        .padding(16)
        .background(RoundedRectangle(cornerRadius: 20, style: .continuous).fill(theme.card))
        .overlay(
            RoundedRectangle(cornerRadius: 20, style: .continuous)
                .strokeBorder(isSelected ? accent.opacity(0.75) : theme.stroke, lineWidth: isSelected ? 1.5 : 0.75)
        )
    }

    private var sparkStatusText: String {
        switch vm.health.condition {
        case .online:
            if let ms = vm.health.latencyMs { return "Connected · \(ms) ms" }
            return "Connected"
        case .degraded:
            return "Bridge reachable · warming up"
        case .offline:
            return "Not connected"
        }
    }

    private func presetChip(label: String, url: String) -> some View {
        Button {
            OpenDeafHaptics.selection()
            draftURL = url
            connectDraftURL()
        } label: {
            Text(label)
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(theme.textSecondary)
                .padding(.horizontal, 10)
                .padding(.vertical, 5)
                .background(Capsule().fill(theme.cardRaised))
                .overlay(Capsule().strokeBorder(theme.stroke, lineWidth: 0.75))
        }
        .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.95, haptic: nil))
    }

    private func connectDraftURL() {
        let trimmed = draftURL.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        urlFocused = false
        editingURL = false
        vm.offlineBundleManager.offlineModeEnabled = false
        vm.updateServerURL(trimmed)
    }

    private func selectionCheck(isSelected: Bool, tint: Color) -> some View {
        ZStack {
            Circle()
                .strokeBorder(isSelected ? tint : theme.strokeStrong, lineWidth: 1.5)
                .frame(width: 22, height: 22)
            if isSelected {
                Circle()
                    .fill(tint)
                    .frame(width: 22, height: 22)
                Image(systemName: "checkmark")
                    .font(.system(size: 11, weight: .bold))
                    .foregroundStyle(theme.inverseText)
            }
        }
    }
}

// MARK: - Minimal Tools & Navigation Drawer Sheet

private struct ToolsDrawerSheet: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    @Environment(\.dismiss) private var dismiss

    var onOpenDocument: () -> Void
    var onOpenCamera: () -> Void
    var onOpenStudio: () -> Void
    var onOpenSettings: () -> Void
    var onOpenDeveloperLab: () -> Void

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    VStack(spacing: 8) {
                        toolRow(
                            title: "Translate Document / PDF",
                            subtitle: "PDF, DOCX, or pasted notices",
                            icon: "doc.text.viewfinder",
                            tint: theme.neuralInk,
                            action: onOpenDocument
                        )
                        toolRow(
                            title: "Camera Sign Capture",
                            subtitle: "Sign to camera → speech",
                            icon: "camera.viewfinder",
                            tint: theme.personalInk,
                            action: onOpenCamera
                        )
                        toolRow(
                            title: "Saved Phrases & Studio",
                            subtitle: vm.phrases.isEmpty
                                ? "Record private home signs"
                                : "\(vm.phrases.count) private family signs",
                            icon: "bookmark.fill",
                            tint: theme.amberInk,
                            action: onOpenStudio
                        )
                    }

                    VStack(alignment: .leading, spacing: 8) {
                        Text("Sign Language")
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(theme.textSecondary)
                            .padding(.leading, 4)
                        PillSegmentedControl(
                            items: SignLanguage.allCases,
                            selection: vm.signLanguage,
                            tint: theme.neural,
                            title: { $0.nativeBadge },
                            onSelect: { vm.selectSignLanguage($0) }
                        )
                    }

                    VStack(spacing: 8) {
                        Button {
                            OpenDeafHaptics.impact(.light)
                            withAnimation(.easeInOut(duration: 0.3)) {
                                vm.highContrastLightMode.toggle()
                            }
                        } label: {
                            HStack(spacing: 12) {
                                Image(systemName: vm.highContrastLightMode ? "sun.max.fill" : "moon.stars.fill")
                                    .font(.system(size: 15, weight: .semibold))
                                    .foregroundStyle(vm.highContrastLightMode ? theme.amberInk : theme.neuralInk)
                                    .frame(width: 34, height: 34)
                                    .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(theme.cardRaised))
                                VStack(alignment: .leading, spacing: 1) {
                                    Text("Appearance")
                                        .font(.system(size: 15, weight: .semibold))
                                        .foregroundStyle(theme.textPrimary)
                                    Text(vm.highContrastLightMode ? "Warm Studio Light" : "Obsidian Studio Dark")
                                        .font(.system(size: 12.5))
                                        .foregroundStyle(theme.textSecondary)
                                }
                                Spacer()
                                Text(vm.highContrastLightMode ? "Light" : "Dark")
                                    .font(.system(size: 12.5, weight: .semibold))
                                    .foregroundStyle(theme.textTertiary)
                            }
                            .padding(12)
                            .background(RoundedRectangle(cornerRadius: 18, style: .continuous).fill(theme.card))
                            .overlay(RoundedRectangle(cornerRadius: 18, style: .continuous).strokeBorder(theme.stroke, lineWidth: 0.75))
                        }
                        .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.98, haptic: nil))

                        toolRow(
                            title: "Developer Lab",
                            subtitle: "55-Bone Lab · Receipts · Diagnostics",
                            icon: "wrench.and.screwdriver.fill",
                            tint: theme.textSecondary,
                            action: onOpenDeveloperLab
                        )
                    }
                }
                .padding(.horizontal, 18)
                .padding(.top, 8)
                .padding(.bottom, 24)
            }
            .background(theme.canvas.ignoresSafeArea())
            .navigationTitle("OpenDeaf")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Button {
                        onOpenSettings()
                    } label: {
                        Image(systemName: "gearshape")
                            .font(.system(size: 15, weight: .semibold))
                            .foregroundStyle(theme.textSecondary)
                    }
                    .accessibilityLabel("Settings")
                }
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") { dismiss() }
                        .font(.system(size: 16, weight: .semibold))
                        .foregroundStyle(theme.neuralInk)
                }
            }
        }
    }

    private func toolRow(
        title: String,
        subtitle: String,
        icon: String,
        tint: Color,
        action: @escaping () -> Void
    ) -> some View {
        Button {
            OpenDeafHaptics.selection()
            action()
        } label: {
            HStack(spacing: 12) {
                Image(systemName: icon)
                    .font(.system(size: 16, weight: .semibold))
                    .foregroundStyle(tint)
                    .frame(width: 36, height: 36)
                    .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(theme.cardRaised))
                VStack(alignment: .leading, spacing: 2) {
                    Text(title)
                        .font(.system(size: 15.5, weight: .semibold))
                        .foregroundStyle(theme.textPrimary)
                    Text(subtitle)
                        .font(.system(size: 12.5))
                        .foregroundStyle(theme.textSecondary)
                        .lineLimit(1)
                }
                Spacer(minLength: 4)
                Image(systemName: "chevron.right")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(theme.textTertiary)
            }
            .padding(12)
            .background(RoundedRectangle(cornerRadius: 18, style: .continuous).fill(theme.card))
            .overlay(RoundedRectangle(cornerRadius: 18, style: .continuous).strokeBorder(theme.stroke, lineWidth: 0.75))
        }
        .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.98, haptic: nil))
    }
}

// MARK: - Developer Lab Sheet (Finger Lab · Verification Receipt · Spark Diagnostics)

private struct DeveloperLabSheet: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    @Environment(\.dismiss) private var dismiss
    @State private var showSparkSamples = false
    var onDismissAll: () -> Void

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    fingerLabSection
                    receiptSection
                    diagnosticsSection
                }
                .padding(.horizontal, 18)
                .padding(.top, 10)
                .padding(.bottom, 28)
            }
            .background(theme.canvas.ignoresSafeArea())
            .navigationTitle("Developer Lab")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") { dismiss() }
                        .font(.system(size: 16, weight: .semibold))
                        .foregroundStyle(theme.neuralInk)
                }
            }
        }
        .sheet(isPresented: $showSparkSamples) {
            SparkMotionSamplePicker(onSelected: {
                showSparkSamples = false
                onDismissAll()
            })
            .environmentObject(vm)
            .odPresentationChrome(theme)
        }
    }

    private var fingerLabSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                SectionLabel("55-Bone Finger Lab · Motion v3", systemImage: "cube.transparent")
                Spacer()
                Button {
                    OpenDeafHaptics.selection()
                    showSparkSamples = true
                } label: {
                    Label("Spark 3D", systemImage: "bolt.fill")
                        .font(OpenDeafType.monoSmall)
                        .foregroundStyle(theme.neuralInk)
                }
                .buttonStyle(.plain)
            }

            Text("Tap any bundled 30 Hz `.od3m` proof to preview it live on the 3D human VRM stage.")
                .font(.system(size: 13))
                .foregroundStyle(theme.textSecondary)

            LazyVGrid(columns: [GridItem(.adaptive(minimum: 145), spacing: 8)], spacing: 8) {
                ForEach(DiagnosticFixture3D.allCases) { fixture in
                    let isSelected = vm.activeDiagnosticFixture == fixture
                    Button {
                        OpenDeafHaptics.impact(.light)
                        vm.selectDiagnosticFixture(isSelected ? nil : fixture)
                        if !isSelected { onDismissAll() }
                    } label: {
                        HStack(spacing: 8) {
                            Image(systemName: fixture.systemImage)
                                .font(.system(size: 13, weight: .semibold))
                                .foregroundStyle(isSelected ? theme.neuralInk : theme.textSecondary)
                            VStack(alignment: .leading, spacing: 1) {
                                Text(fixture.shortTitle)
                                    .font(.system(size: 13.5, weight: .semibold))
                                    .foregroundStyle(theme.textPrimary)
                                Text(fixture.subtitle)
                                    .font(OpenDeafType.monoSmall)
                                    .foregroundStyle(theme.textTertiary)
                                    .lineLimit(1)
                            }
                            Spacer(minLength: 0)
                        }
                        .padding(.horizontal, 11)
                        .padding(.vertical, 9)
                        .background(RoundedRectangle(cornerRadius: 14, style: .continuous).fill(isSelected ? theme.neural.opacity(0.14) : theme.cardRaised))
                        .overlay(
                            RoundedRectangle(cornerRadius: 14, style: .continuous)
                                .strokeBorder(isSelected ? theme.neural.opacity(0.65) : theme.stroke, lineWidth: isSelected ? 1.5 : 0.75)
                        )
                    }
                    .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.96, haptic: nil))
                }
            }

            if vm.isMotionV3Preview {
                HStack(spacing: 8) {
                    Button {
                        OpenDeafHaptics.selection()
                        vm.toggleStageCameraAngle()
                    } label: {
                        Label("Camera \(abs(vm.stageCameraYawDegrees) < 1 ? "0°" : "45°")", systemImage: "rotate.3d")
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(theme.neuralInk)
                            .padding(.horizontal, 12)
                            .frame(height: 34)
                            .background(Capsule().fill(theme.neural.opacity(0.12)))
                    }
                    .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.95, haptic: nil))

                    Button {
                        OpenDeafHaptics.selection()
                        vm.selectDiagnosticFixture(nil)
                    } label: {
                        Text("Exit Lab Preview")
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(theme.amberInk)
                            .padding(.horizontal, 12)
                            .frame(height: 34)
                            .background(Capsule().fill(theme.amber.opacity(0.12)))
                    }
                    .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.95, haptic: nil))
                }
            }
        }
        .glassCard(cornerRadius: 22, padding: 16)
    }

    private var receiptSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            SectionLabel("Verification Receipt", systemImage: "checkmark.seal")

            if let receipt = vm.activeCivicReceipt {
                HStack(spacing: 8) {
                    Image(systemName: receipt.verificationPassed ? "checkmark.seal.fill" : "exclamationmark.triangle.fill")
                        .foregroundStyle(receipt.verificationPassed ? theme.personalInk : theme.amberInk)
                    Text(receipt.bendLawsVerified ? "Bend 10/10 ✓" : "Civic Receipt")
                        .font(.system(size: 13, weight: .bold, design: .monospaced))
                        .foregroundStyle(theme.textPrimary)
                    Text("· \(Int((receipt.anchorCoverage * 100).rounded()))% 詞庫 · \(receipt.droppedTokenCount) 丟詞")
                        .font(.system(size: 12.5, weight: .medium))
                        .foregroundStyle(theme.textSecondary)
                    Spacer()
                    Text("#\(String(receipt.manifestHash.prefix(6)))")
                        .font(OpenDeafType.monoSmall)
                        .foregroundStyle(theme.textTertiary)
                }

                if !receipt.semanticMatches.isEmpty {
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 6) {
                            ForEach(receipt.semanticMatches) { match in
                                TagChip("\(match.surface) → \(match.matchedKey)", tint: theme.neuralInk)
                            }
                        }
                    }
                }

                ForEach(receipt.clauses) { clause in
                    VStack(alignment: .leading, spacing: 2) {
                        Text(clause.text)
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(theme.textPrimary)
                        Text(clause.glosses.joined(separator: " · "))
                            .font(OpenDeafType.monoSmall)
                            .foregroundStyle(theme.textSecondary)
                    }
                    .padding(.vertical, 2)
                }
            } else {
                Text("Sign a phrase with Spark Pro to inspect Bend 10/10 verification receipts, coverage, and gloss alignment.")
                    .font(.system(size: 13))
                    .foregroundStyle(theme.textSecondary)
            }
        }
        .glassCard(cornerRadius: 22, padding: 16)
    }

    private var diagnosticsSection: some View {
        let health = vm.health
        return VStack(alignment: .leading, spacing: 10) {
            HStack {
                SectionLabel("Bridge Telemetry", systemImage: "antenna.radiowaves.left.and.right")
                Spacer()
                Button {
                    OpenDeafHaptics.impact(.light)
                    vm.refreshHealth()
                } label: {
                    Image(systemName: "arrow.clockwise")
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(theme.neuralInk)
                }
                .buttonStyle(.plain)
            }

            HStack(spacing: 8) {
                TagChip(health.neuralBackend, systemImage: "cpu", tint: health.neuralAvailable ? theme.neuralInk : theme.textTertiary)
                TagChip(health.latencyText, systemImage: "speedometer", tint: theme.textSecondary)
                if let ms = vm.lastOfflineLatencyMs, ms > 0 {
                    TagChip(String(format: "ANE %.0fms", ms), systemImage: "bolt.fill", tint: theme.personalInk)
                }
            }

            Text(vm.serverURL)
                .font(OpenDeafType.monoSmall)
                .foregroundStyle(theme.textTertiary)
        }
        .glassCard(cornerRadius: 22, padding: 16)
    }
}

private struct SparkMotionSamplePicker: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.dismiss) private var dismiss
    @State private var samples: [MotionV3SamplesResponse.Sample]?
    @State private var loadError: String?
    var onSelected: () -> Void

    var body: some View {
        NavigationStack {
            Group {
                if let loadError {
                    ContentUnavailableView(
                        "Couldn’t load Spark samples", systemImage: "bolt.slash",
                        description: Text(loadError))
                } else if let samples {
                    if samples.isEmpty {
                        ContentUnavailableView("No Spark samples", systemImage: "cube.transparent")
                    } else {
                        List(samples) { sample in
                            Button {
                                vm.previewBridgeSample(sample.name)
                                onSelected()
                            } label: {
                                LabeledContent(sample.name) {
                                    Text(ByteCountFormatter.string(
                                        fromByteCount: Int64(sample.sizeBytes), countStyle: .file))
                                }
                            }
                        }
                    }
                } else {
                    ProgressView("Loading Spark samples")
                }
            }
            .navigationTitle("Spark 3D Samples")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Done") { dismiss() }
                }
            }
        }
        .task {
            do {
                samples = try await vm.fetchMotionV3Samples()
            } catch {
                if !Task.isCancelled { loadError = error.localizedDescription }
            }
        }
    }
}

// MARK: - Camera Full-Screen Modal Wrapper

private struct CameraModalContainer: View {
    var onClose: () -> Void

    var body: some View {
        CameraSignerView()
            .overlay(alignment: .topLeading) {
                Button {
                    OpenDeafHaptics.impact(.light)
                    onClose()
                } label: {
                    Image(systemName: "xmark")
                        .font(.system(size: 15, weight: .bold))
                        .foregroundStyle(Color.white)
                        .frame(width: 40, height: 40)
                        .background(Circle().fill(.ultraThinMaterial))
                        .overlay(Circle().strokeBorder(Color.white.opacity(0.18), lineWidth: 0.75))
                        .environment(\.colorScheme, .dark)
                }
                .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.9, haptic: nil))
                .padding(.leading, 16)
                .padding(.top, 56)
                .accessibilityLabel("Close camera")
            }
    }
}

// MARK: - Strict Safety Guardrail Card (Only shown when user enables Strict Guardrail in Settings)

private struct SafetyGuardrailCard: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme

    var body: some View {
        let caption = vm.activeCaptionText
        VStack(alignment: .leading, spacing: 16) {
            HStack(spacing: 12) {
                Image(systemName: "shield.lefthalf.filled")
                    .font(.system(size: 20, weight: .bold))
                    .foregroundStyle(Color.white)
                    .frame(width: 42, height: 42)
                    .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(theme.crimson))
                VStack(alignment: .leading, spacing: 2) {
                    Text("Strict Safety Guardrail")
                        .font(.system(size: 16, weight: .bold))
                        .foregroundStyle(theme.crimsonInk)
                    Text(vm.safetyReason.isEmpty ? "Caption-only mode active for high-stakes details" : vm.safetyReason)
                        .font(.system(size: 12.5, weight: .medium))
                        .foregroundStyle(theme.textSecondary)
                        .lineLimit(2)
                }
                Spacer(minLength: 36)
            }

            Rectangle().fill(theme.crimson.opacity(0.35)).frame(height: 0.75)

            Text(caption)
                .font(.system(size: 28, weight: .bold))
                .minimumScaleFactor(0.5)
                .foregroundStyle(theme.textPrimary)
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
                .textSelection(.enabled)

            HStack(alignment: .top, spacing: 10) {
                Image(systemName: "person.2.wave.2.fill")
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundStyle(theme.crimsonInk)
                Text("Verify medication, dosage, financial, legal, or emergency details in writing or with a qualified interpreter.")
                    .font(.system(size: 13.5, weight: .medium))
                    .foregroundStyle(theme.textPrimary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .padding(12)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(RoundedRectangle(cornerRadius: 14, style: .continuous).fill(theme.crimson.opacity(theme.isLight ? 0.08 : 0.14)))
            .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous).strokeBorder(theme.crimson.opacity(0.45), lineWidth: 0.75))
        }
        .padding(20)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .transaction { $0.animation = nil }
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Strict safety guardrail. Caption only.")
    }
}

// MARK: - Timeline Scrubber (Shared with PersonalStudioView)

/// Tactile timeline scrubber. Track thickens while dragging; supports VoiceOver adjustments.
struct TimelineScrubber: View {
    @Binding var progress: Double
    var tint: Color
    @Environment(\.odTheme) private var theme
    @Environment(\.isEnabled) private var isEnabled
    @State private var isDragging = false

    var body: some View {
        GeometryReader { proxy in
            let width = max(1, proxy.size.width)
            let clamped = min(1, max(0, progress))
            let trackHeight: CGFloat = isDragging ? 6 : 4
            ZStack(alignment: .leading) {
                Capsule().fill(theme.strokeStrong.opacity(0.75)).frame(height: trackHeight)
                Capsule()
                    .fill(tint)
                    .frame(width: max(trackHeight, width * clamped), height: trackHeight)
                Circle()
                    .fill(theme.isLight ? Color.white : theme.textPrimary)
                    .frame(width: isDragging ? 16 : 12, height: isDragging ? 16 : 12)
                    .shadow(color: tint.opacity(0.5), radius: isDragging ? 6 : 3)
                    .overlay(Circle().strokeBorder(tint, lineWidth: 1.8))
                    .offset(x: max(0, min(width - (isDragging ? 16 : 12), width * clamped - (isDragging ? 8 : 6))))
            }
            .frame(maxHeight: .infinity)
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { value in
                        guard isEnabled else { return }
                        if !isDragging {
                            isDragging = true
                            OpenDeafHaptics.selection()
                        }
                        progress = Double(min(1, max(0, value.location.x / width)))
                    }
                    .onEnded { _ in
                        isDragging = false
                    }
            )
            .animation(.spring(response: 0.24, dampingFraction: 0.78), value: isDragging)
        }
        .frame(height: 28)
        .accessibilityElement()
        .accessibilityLabel("Playback position")
        .accessibilityValue("\(Int((progress * 100).rounded())) percent")
        .accessibilityAdjustableAction { direction in
            switch direction {
            case .increment: progress = min(1, progress + 0.1)
            case .decrement: progress = max(0, progress - 0.1)
            @unknown default: break
            }
        }
    }
}

// MARK: - Giant Caption (Across-the-Table Fullscreen View)

/// Full-screen, 48pt+ caption for across the table. Can flip 180° so the person opposite reads it upright.
struct GiantCaptionView: View {
    var caption: String
    var tier: PlaybackTier
    @Environment(\.dismiss) private var dismiss
    @Environment(\.odTheme) private var theme
    @State private var flipped = false

    var body: some View {
        ZStack {
            theme.canvas.ignoresSafeArea()
            if tier != .blockedHighStakes {
                AmbientGlow(color: theme.neural, intensity: 0.4).ignoresSafeArea()
            }

            VStack(spacing: 16) {
                HStack(spacing: 10) {
                    Spacer()
                    GlassIconButton(
                        systemName: "arrow.triangle.2.circlepath",
                        size: 46,
                        accessibilityLabel: flipped ? "Turn caption upright" : "Flip caption for across the table"
                    ) {
                        OpenDeafHaptics.impact(.medium)
                        withAnimation(.spring(response: 0.5, dampingFraction: 0.82)) { flipped.toggle() }
                    }
                    GlassIconButton(systemName: "xmark", size: 46, accessibilityLabel: "Close") {
                        dismiss()
                    }
                }

                GeometryReader { proxy in
                    ScrollView {
                        Text(caption.isEmpty ? "…" : caption)
                            .font(.system(size: 54, weight: .bold))
                            .minimumScaleFactor(0.7)
                            .foregroundStyle(theme.textPrimary)
                            .multilineTextAlignment(.center)
                            .lineSpacing(6)
                            .frame(maxWidth: .infinity, minHeight: proxy.size.height)
                            .textSelection(.enabled)
                    }
                    .scrollBounceBehavior(.basedOnSize)
                }
                .rotationEffect(.degrees(flipped ? 180 : 0))

                Text(flipped ? "Flipped for across the table" : "Turn the phone toward the reader")
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(theme.textTertiary)
            }
            .padding(20)
        }
        .onAppear { UIApplication.shared.isIdleTimerDisabled = true }
        .onDisappear { UIApplication.shared.isIdleTimerDisabled = false }
        .statusBarHidden()
    }
}

// MARK: - Presentation Chrome Helper

extension View {
    /// Re-applies theme + color scheme to modal presentations so sheets always match the app.
    func odPresentationChrome(_ theme: OpenDeafTheme) -> some View {
        self
            .environment(\.odTheme, theme)
            .preferredColorScheme(theme.isLight ? .light : .dark)
            .presentationBackground(theme.canvas)
    }
}
