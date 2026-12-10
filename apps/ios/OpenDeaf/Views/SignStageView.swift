import SwiftUI
import UIKit

/// Family → Dad hero stage: type or speak, and OpenDeaf shows the safest faithful rendering —
/// Dad's own recorded sign, an OpenSign V3 3D sign, or a large caption when signs aren't safe.
struct SignStageView: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    @State private var showGiantCaption = false
    @State private var showExportSheet = false

    var body: some View {
        ScrollView {
            VStack(spacing: 14) {
                HeroStageCard(showGiantCaption: $showGiantCaption, showExportSheet: $showExportSheet)
                    .containerRelativeFrame(.vertical) { length, _ in
                        min(max(length * 0.47, 300), 660)
                    }

                StageControlStrip(showExportSheet: $showExportSheet)

                CivicReceiptRibbon()

                FingerLabRibbon()

                QuickPhraseRibbon()

                ComposerDock()
            }
            .padding(.horizontal, OpenDeafLayout.gutter)
            .padding(.top, 10)
            .padding(.bottom, OpenDeafLayout.tabBarClearance)
            .frame(maxWidth: OpenDeafLayout.contentMaxWidth)
            .frame(maxWidth: .infinity)
        }
        .scrollDismissesKeyboard(.interactively)
        .safeAreaInset(edge: .top, spacing: 0) {
            StageHeaderBar()
        }
        .fullScreenCover(isPresented: $showGiantCaption) {
            GiantCaptionView(caption: vm.editedCaption ?? vm.displayCaption, tier: vm.selectedTier)
                .odPresentationChrome(theme)
        }
        .sheet(isPresented: $showExportSheet) {
            SignExportSheet()
                .environmentObject(vm)
                .odPresentationChrome(theme)
                .presentationDetents([.large])
                .presentationDragIndicator(.visible)
        }
    }
}

// MARK: - Civic Receipt & High-Stakes Safety Banner

private struct CivicReceiptRibbon: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    @State private var expanded = false

    var body: some View {
        if let receipt = vm.activeCivicReceipt {
            VStack(spacing: 8) {
                if receipt.safetyBannerRequired {
                    HStack(alignment: .top, spacing: 10) {
                        Image(systemName: "exclamationmark.shield.fill")
                            .font(.system(size: 18, weight: .bold))
                            .foregroundStyle(Color.white)
                            .frame(width: 32, height: 32)
                            .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(theme.crimson))
                        VStack(alignment: .leading, spacing: 2) {
                            Text("高風險醫療／政務提醒")
                                .font(.system(size: 13, weight: .heavy))
                                .foregroundStyle(theme.crimsonInk)
                            Text("此句涉及劑量、醫療或緊急資訊，請同時核對原文或由註冊手語傳譯員確認。")
                                .font(.system(size: 12, weight: .medium))
                                .foregroundStyle(theme.textSecondary)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                        Spacer(minLength: 4)
                    }
                    .padding(12)
                    .background(
                        RoundedRectangle(cornerRadius: 16, style: .continuous)
                            .fill(theme.crimson.opacity(theme.isLight ? 0.08 : 0.14))
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: 16, style: .continuous)
                            .strokeBorder(theme.crimson.opacity(0.35), lineWidth: 1)
                    )
                }

                VStack(alignment: .leading, spacing: 10) {
                    Button {
                        OpenDeafHaptics.impact(.light)
                        withAnimation(.spring(response: 0.32, dampingFraction: 0.85)) {
                            expanded.toggle()
                        }
                    } label: {
                        HStack(spacing: 8) {
                            Image(systemName: receipt.verificationPassed ? "checkmark.seal.fill" : "exclamationmark.triangle.fill")
                                .font(.system(size: 14, weight: .semibold))
                                .foregroundStyle(receipt.verificationPassed ? theme.neural : theme.amber)

                            Text(receipt.bendLawsVerified ? "Bend 10/10 ✓" : "Civic Receipt")
                                .font(.system(size: 12, weight: .bold, design: .monospaced))
                                .foregroundStyle(theme.textPrimary)

                            Text("· \(Int((receipt.anchorCoverage * 100).rounded()))% 詞庫 · \(receipt.droppedTokenCount) 丟詞")
                                .font(.system(size: 12, weight: .medium))
                                .foregroundStyle(theme.textSecondary)
                                .lineLimit(1)

                            Spacer(minLength: 4)

                            Text("#\(String(receipt.manifestHash.prefix(6)))")
                                .font(OpenDeafType.monoSmall)
                                .foregroundStyle(theme.textTertiary)

                            Image(systemName: expanded ? "chevron.up" : "chevron.down")
                                .font(.system(size: 11, weight: .semibold))
                                .foregroundStyle(theme.textTertiary)
                        }
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)

                    if expanded {
                        Divider().overlay(theme.stroke)

                        if !receipt.semanticMatches.isEmpty {
                            HStack(spacing: 6) {
                                Text("語義配對")
                                    .font(.system(size: 11, weight: .bold))
                                    .foregroundStyle(theme.textTertiary)
                                ForEach(receipt.semanticMatches) { match in
                                    Text("\(match.surface) → \(match.matchedKey)")
                                        .font(.system(size: 11, weight: .semibold))
                                        .foregroundStyle(theme.neural)
                                        .padding(.horizontal, 8)
                                        .padding(.vertical, 3)
                                        .background(Capsule().fill(theme.neural.opacity(0.12)))
                                }
                            }
                        }

                        VStack(alignment: .leading, spacing: 6) {
                            ForEach(receipt.clauses) { clause in
                                HStack(alignment: .top, spacing: 8) {
                                    Text(polarityLabel(clause.polarity))
                                        .font(.system(size: 10, weight: .bold))
                                        .foregroundStyle(clause.polarity == "affirmative" ? theme.neural : theme.crimsonInk)
                                        .padding(.horizontal, 6)
                                        .padding(.vertical, 2)
                                        .background(
                                            Capsule().fill(
                                                (clause.polarity == "affirmative" ? theme.neural : theme.crimson)
                                                    .opacity(0.14)
                                            )
                                        )
                                    VStack(alignment: .leading, spacing: 2) {
                                        Text(clause.text)
                                            .font(.system(size: 12, weight: .semibold))
                                            .foregroundStyle(theme.textPrimary)
                                        Text(clause.glosses.joined(separator: " · "))
                                            .font(.system(size: 11, weight: .regular, design: .monospaced))
                                            .foregroundStyle(theme.textSecondary)
                                    }
                                }
                            }
                        }

                        if !receipt.oovSpans.isEmpty {
                            Text("未收錄詞條：\(receipt.oovSpans.joined(separator: "、"))")
                                .font(.system(size: 11, weight: .medium))
                                .foregroundStyle(theme.textTertiary)
                        }
                    }
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 10)
                .background(
                    RoundedRectangle(cornerRadius: 16, style: .continuous)
                        .fill(theme.card.opacity(theme.isLight ? 1 : 0.85))
                )
                .overlay(
                    RoundedRectangle(cornerRadius: 16, style: .continuous)
                        .strokeBorder(theme.stroke, lineWidth: 1)
                )
            }
            .transition(.opacity.combined(with: .move(edge: .top)))
        }
    }

    private func polarityLabel(_ polarity: String) -> String {
        switch polarity {
        case "negative": return "否定"
        case "neg_modal": return "無須"
        default: return "肯定"
        }
    }
}

// MARK: - Header

private struct StageHeaderBar: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme

    var body: some View {
        VStack(spacing: 10) {
            HStack(spacing: 10) {
                OpenDeafEmblem(size: 30)
                VStack(alignment: .leading, spacing: 0) {
                    Text("OpenDeaf")
                        .font(.system(size: 17, weight: .bold))
                        .foregroundStyle(theme.textPrimary)
                    Text("FAMILY → DAD")
                        .font(OpenDeafType.label)
                        .tracking(1)
                        .foregroundStyle(theme.textTertiary)
                }
                Spacer(minLength: 8)
                HealthStatusPill(health: vm.health) {
                    OpenDeafHaptics.impact(.light)
                    withAnimation(.spring(response: 0.4, dampingFraction: 0.82)) {
                        vm.selectedTab = .settings
                    }
                }
            }

            PillSegmentedControl(
                items: SignLanguage.allCases,
                selection: vm.signLanguage,
                tint: theme.neural,
                title: { $0.nativeBadge },
                onSelect: { vm.selectSignLanguage($0) }
            )
            .accessibilityLabel("Sign language")
        }
        .padding(.horizontal, OpenDeafLayout.gutter)
        .padding(.top, 6)
        .padding(.bottom, 10)
        .frame(maxWidth: OpenDeafLayout.contentMaxWidth)
        .frame(maxWidth: .infinity)
        .background {
            Rectangle().fill(.ultraThinMaterial)
            Rectangle().fill(theme.canvas.opacity(theme.isLight ? 0.55 : 0.6))
        }
        .overlay(alignment: .bottom) {
            Rectangle().fill(theme.stroke).frame(height: 0.5)
        }
    }
}

/// Compact live Spark GB10 status pill (`opensign-v3` + latency). Taps jump to Connect.
struct HealthStatusPill: View {
    var health: BridgeHealthStatus
    var action: () -> Void
    @Environment(\.odTheme) private var theme

    var body: some View {
        let condition = health.condition
        let color = theme.color(for: condition)
        Button(action: action) {
            HStack(spacing: 4) {
                PulseStatusDot(color: color, isActive: condition == .online, size: 7)
                    .frame(width: 16, height: 16)
                Text(primaryText)
                    .font(.system(size: 12, weight: .semibold, design: .monospaced))
                    .foregroundStyle(theme.textPrimary)
                    .lineLimit(1)
                if condition != .offline {
                    Text(health.latencyText)
                        .font(OpenDeafType.monoSmall)
                        .foregroundStyle(latencyColor)
                        .monospacedDigit()
                        .contentTransition(.numericText())
                }
            }
            .padding(.leading, 6)
            .padding(.trailing, 11)
            .padding(.vertical, 6)
            .background {
                Capsule().fill(theme.card.opacity(theme.isLight ? 1 : 0.85))
            }
            .overlay(Capsule().strokeBorder(color.opacity(0.35), lineWidth: 1))
        }
        .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.95, haptic: nil))
        .accessibilityLabel(accessibilityText)
        .accessibilityHint("Opens connection settings")
    }

    private var primaryText: String {
        switch health.condition {
        case .online: return health.neuralBackend
        case .degraded: return "Spark · no neural"
        case .offline: return "Offline"
        }
    }

    private var latencyColor: Color {
        guard let ms = health.latencyMs else { return theme.textTertiary }
        return ms > 1500 ? theme.amberInk : theme.textSecondary
    }

    private var accessibilityText: String {
        switch health.condition {
        case .online: return "Spark online, \(health.neuralBackend), \(health.latencyText)"
        case .degraded: return "Spark reachable, neural model unavailable"
        case .offline: return "Spark offline"
        }
    }
}

// MARK: - Hero Stage

private struct HeroStageCard: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    @Binding var showGiantCaption: Bool
    @Binding var showExportSheet: Bool

    private enum StageMode: Equatable { case player, captionCard, guardrail }

    private var mode: StageMode {
        if vm.activeMotionV3 != nil || vm.isMotionV3Preview { return .player }
        if vm.selectedTier == .blockedHighStakes { return .guardrail }
        if vm.isGeneratingNeural { return .player }
        if vm.selectedTier == .captionOnly { return .captionCard }
        if vm.unrestrictedLiveMode { return .player }
        switch vm.selectedTier {
        case .blockedHighStakes: return .guardrail
        case .captionOnly, .verifying: return .captionCard
        case .personalClip, .neuralBiLM, .composedPreview: return .player
        }
    }

    var body: some View {
        let tierColor = theme.tierColor(vm.selectedTier)
        let shape = RoundedRectangle(cornerRadius: 30, style: .continuous)

        ZStack {
            shape.fill(mode == .guardrail ? guardrailSurface : theme.card)

            if mode != .guardrail {
                AmbientGlow(color: tierColor)
                    .clipShape(shape)
                    .animation(.easeInOut(duration: 0.6), value: vm.selectedTier)
            }

            Group {
                switch mode {
                case .player:
                    playerLayer
                        .transition(.opacity.combined(with: .scale(scale: 0.98)))
                case .captionCard:
                    CaptionOnlyStageCard()
                        .transition(.opacity)
                case .guardrail:
                    SafetyGuardrailCard()
                        .transition(.identity)
                }
            }
            .clipShape(shape)
        }
        .overlay {
            shape.strokeBorder(
                mode == .guardrail ? theme.crimson : tierColor.opacity(theme.isLight ? 0.35 : 0.28),
                lineWidth: mode == .guardrail ? 2 : 1
            )
        }
        .overlay(alignment: .topLeading) { topLeadingBadges.padding(14) }
        .overlay(alignment: .topTrailing) {
            HStack(spacing: 8) {
                if vm.activeMotionV3 != nil {
                    Button {
                        OpenDeafHaptics.selection()
                        vm.toggleStageCameraAngle()
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: "rotate.3d")
                                .font(.system(size: 11, weight: .bold))
                            Text(abs(vm.stageCameraYawDegrees) < 1 ? "0°" : "45°")
                                .font(OpenDeafType.monoSmall)
                        }
                        .foregroundStyle(theme.neuralInk)
                        .padding(.horizontal, 10)
                        .frame(height: 40)
                        .background(Capsule().fill(.ultraThinMaterial))
                        .overlay(Capsule().strokeBorder(theme.neural.opacity(0.45), lineWidth: 1))
                    }
                    .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.92, haptic: nil))
                    .accessibilityLabel("Toggle 3D camera angle between 0 and 45 degrees")
                }
                if mode == .player && !vm.isGeneratingNeural && (vm.activeMotionV3 != nil || vm.activeClip != nil) {
                    GlassIconButton(
                        systemName: "square.and.arrow.up",
                        size: 40,
                        tint: theme.neuralInk,
                        accessibilityLabel: "Export sign as GIF or WhatsApp video"
                    ) {
                        OpenDeafHaptics.selection()
                        showExportSheet = true
                    }
                }
                GlassIconButton(
                    systemName: "arrow.up.left.and.arrow.down.right",
                    size: 40,
                    accessibilityLabel: "Show giant caption for across the table"
                ) {
                    showGiantCaption = true
                }
            }
            .padding(14)
        }
        .shadow(color: theme.shadow, radius: 24, y: 14)
        .animation(mode == .guardrail ? nil : .spring(response: 0.5, dampingFraction: 0.86), value: mode)
    }

    private var guardrailSurface: Color {
        theme.isLight ? Color(hex: 0xFFF1F3) : Color(hex: 0x1A0A11)
    }

    @ViewBuilder
    private var topLeadingBadges: some View {
        if mode == .guardrail {
            EmptyView()
        } else {
            HStack(spacing: 8) {
                if let title = vm.activeDiagnosticFixture?.shortTitle ?? vm.activeBridgeSampleName {
                    HStack(spacing: 6) {
                        Image(systemName: "cube.transparent.fill")
                            .font(.system(size: 10, weight: .bold))
                            .foregroundStyle(theme.neuralInk)
                        Text("3D v3 · \(title)")
                            .font(OpenDeafType.monoSmall)
                            .foregroundStyle(theme.neuralInk)
                            .lineLimit(1)
                        Button {
                            OpenDeafHaptics.selection()
                            vm.selectDiagnosticFixture(nil)
                        } label: {
                            Image(systemName: "xmark.circle.fill")
                                .font(.system(size: 12))
                                .foregroundStyle(theme.textSecondary)
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel("Exit 3D Finger Lab")
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .background(Capsule().fill(.ultraThinMaterial))
                    .overlay(Capsule().strokeBorder(theme.neural.opacity(0.5), lineWidth: 1))
                } else if vm.activeMotionV3 != nil {
                    TagChip("Motion v3", systemImage: "cube.transparent", tint: theme.neuralInk)
                } else {
                    TierBadgePill(tier: vm.selectedTier, compact: true)
                        .animation(.spring(response: 0.4, dampingFraction: 0.8), value: vm.selectedTier)
                }
                if vm.isGeneratingNeural {
                    HStack(spacing: 6) {
                        ProgressView()
                            .controlSize(.mini)
                            .tint(theme.neural)
                        Text("Generating")
                            .font(OpenDeafType.monoSmall)
                            .foregroundStyle(theme.neuralInk)
                    }
                    .padding(.horizontal, 9)
                    .padding(.vertical, 5)
                    .background(Capsule().fill(.ultraThinMaterial))
                    .overlay(Capsule().strokeBorder(theme.neural.opacity(0.35), lineWidth: 1))
                    .transition(.opacity.combined(with: .move(edge: .leading)))
                    .accessibilityLabel("Generating neural sign preview")
                }
            }
            .animation(.spring(response: 0.4, dampingFraction: 0.8), value: vm.isGeneratingNeural)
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

            let caption = vm.editedCaption ?? vm.displayCaption
            if !caption.isEmpty {
                Text(caption)
                    .font(.system(size: 22, weight: .semibold))
                    .foregroundStyle(theme.textPrimary)
                    .multilineTextAlignment(.center)
                    .lineLimit(2)
                    .minimumScaleFactor(0.8)
                    .padding(.horizontal, 18)
                    .padding(.top, 28)
                    .padding(.bottom, 16)
                    .frame(maxWidth: .infinity)
                    .background {
                        LinearGradient(
                            colors: [theme.card.opacity(0), theme.card.opacity(0.92)],
                            startPoint: .top,
                            endPoint: .bottom
                        )
                    }
                    .contentTransition(.opacity)
                    .accessibilityLabel("Caption: \(caption)")
            }
        }
        .onDisappear {
            if let generation { vm.finishPlayback(generation: generation, reason: .stageDetached) }
        }
    }
}

// MARK: - Caption Only / Verifying

private struct CaptionOnlyStageCard: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme

    var body: some View {
        let tier = vm.selectedTier
        let caption = vm.editedCaption ?? vm.displayCaption
        VStack(spacing: 18) {
            Spacer(minLength: 52)

            ZStack {
                Circle()
                    .fill(theme.tierColor(tier).opacity(theme.isLight ? 0.12 : 0.14))
                    .frame(width: 56, height: 56)
                if tier == .verifying {
                    ProgressView()
                        .tint(theme.amber)
                } else {
                    Image(systemName: tier.systemImage)
                        .font(.system(size: 22, weight: .semibold))
                        .foregroundStyle(theme.tierInk(tier))
                }
            }

            Text(caption.isEmpty ? "Type or speak below to begin" : caption)
                .font(.system(size: caption.isEmpty ? 22 : 32, weight: .bold))
                .foregroundStyle(caption.isEmpty ? theme.textTertiary : theme.textPrimary)
                .multilineTextAlignment(.center)
                .minimumScaleFactor(0.6)
                .lineLimit(5)
                .contentTransition(.opacity)

            Text(explanation)
                .font(.system(size: 15, weight: .regular))
                .foregroundStyle(theme.textSecondary)
                .multilineTextAlignment(.center)
                .lineSpacing(2)
                .frame(maxWidth: 440)

            Spacer(minLength: 16)
        }
        .padding(.horizontal, 24)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .accessibilityElement(children: .combine)
    }

    private var explanation: String {
        if vm.selectedTier == .verifying {
            return "Checking the sign plan against OpenDeaf's safety rules. Signs appear only after the plan is verified."
        }
        if !vm.safetyReason.isEmpty {
            return vm.safetyReason
        }
        return "Not in the verified everyday vocabulary yet, so OpenDeaf shows the words instead of guessing signs."
    }
}

// MARK: - Safety Guardrail

/// Unmistakable, motionless, caption-only card for high-stakes content (medication, dosage, money…).
private struct SafetyGuardrailCard: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme

    var body: some View {
        let caption = vm.editedCaption ?? vm.displayCaption
        VStack(alignment: .leading, spacing: 16) {
            HStack(spacing: 12) {
                Image(systemName: "shield.lefthalf.filled")
                    .font(.system(size: 22, weight: .bold))
                    .foregroundStyle(Color.white)
                    .frame(width: 46, height: 46)
                    .background(RoundedRectangle(cornerRadius: 14, style: .continuous).fill(theme.crimson))
                VStack(alignment: .leading, spacing: 2) {
                    Text(PlaybackTier.blockedHighStakes.badgeTitle)
                        .font(.system(size: 17, weight: .heavy))
                        .foregroundStyle(theme.crimsonInk)
                        .fixedSize(horizontal: false, vertical: true)
                    Text(vm.safetyReason.isEmpty ? "Signing is off for this message" : vm.safetyReason)
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(theme.textSecondary)
                        .lineLimit(2)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer(minLength: 44)
            }

            Rectangle().fill(theme.crimson.opacity(0.4)).frame(height: 1)

            // Shrinks to fit rather than clipping: the full caption must always be readable.
            Text(caption)
                .font(.system(size: 30, weight: .bold))
                .minimumScaleFactor(0.45)
                .foregroundStyle(theme.textPrimary)
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
                .textSelection(.enabled)
                .layoutPriority(1)

            HStack(alignment: .top, spacing: 10) {
                Image(systemName: "person.2.wave.2.fill")
                    .font(.system(size: 15, weight: .semibold))
                    .foregroundStyle(theme.crimsonInk)
                Text("Dosage, medication, money, legal or emergency details need a qualified human interpreter. Confirm together in writing.")
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundStyle(theme.textPrimary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .padding(12)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(RoundedRectangle(cornerRadius: 14, style: .continuous).fill(theme.crimson.opacity(theme.isLight ? 0.1 : 0.14)))
            .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous).strokeBorder(theme.crimson.opacity(0.5), lineWidth: 1))
        }
        .padding(20)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .transaction { $0.animation = nil }
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Safety guardrail. Caption only.")
    }
}

// MARK: - Control Strip

private struct StageControlStrip: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    @Binding var showExportSheet: Bool

    var body: some View {
        let playable = vm.selectedTier.isPlayable || vm.activeMotionV3 != nil
        let canExport = playable && !vm.isGeneratingNeural && (vm.activeMotionV3 != nil || vm.activeClip != nil)
        let tint = playable ? theme.tierColor(vm.selectedTier) : theme.slate
        VStack(spacing: 12) {
            HStack(spacing: 10) {
                GlassIconButton(
                    systemName: vm.isPlaying ? "pause.fill" : "play.fill",
                    size: 48,
                    tint: tint,
                    filled: true,
                    accessibilityLabel: vm.isPlaying ? "Pause" : "Play"
                ) {
                    vm.togglePlayback()
                }
                GlassIconButton(systemName: "gobackward", size: 40, accessibilityLabel: "Replay") {
                    vm.replayCurrentClip()
                }
                TimelineScrubber(progress: $vm.playbackProgress, tint: tint)
                Text(timeText)
                    .font(OpenDeafType.monoSmall)
                    .foregroundStyle(theme.textSecondary)
                    .monospacedDigit()
                    .frame(minWidth: 64, alignment: .trailing)
            }

            HStack(spacing: 10) {
                SectionLabel("Speed", systemImage: "tortoise")
                    .fixedSize()
                PillSegmentedControl(
                    items: PlaybackSpeed.allCases,
                    selection: vm.playbackSpeed,
                    tint: tint,
                    title: { $0.label },
                    onSelect: { vm.playbackSpeed = $0 }
                )
                .frame(maxWidth: 230)
                .accessibilityLabel("Playback speed")

                Spacer(minLength: 4)

                Button {
                    OpenDeafHaptics.selection()
                    showExportSheet = true
                } label: {
                    HStack(spacing: 5) {
                        Image(systemName: "square.and.arrow.up")
                            .font(.system(size: 12, weight: .bold))
                        Text("GIF")
                            .font(.system(size: 12, weight: .bold, design: .monospaced))
                    }
                    .foregroundStyle(canExport ? theme.neuralInk : theme.textTertiary)
                    .padding(.horizontal, 11)
                    .frame(height: 36)
                    .background(Capsule().fill(theme.neural.opacity(canExport ? 0.14 : 0.05)))
                    .overlay(Capsule().strokeBorder(theme.neural.opacity(canExport ? 0.45 : 0.15), lineWidth: 1))
                }
                .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.94, haptic: nil))
                .disabled(!canExport)
                .accessibilityLabel("Export as GIF or WhatsApp video")
            }
        }
        .glassCard(cornerRadius: 22, padding: 14)
        .disabled(!playable)
        .opacity(playable ? 1 : 0.55)
        .animation(.easeInOut(duration: 0.25), value: playable)
    }

    private var timeText: String {
        let duration: Double
        if let chunk = vm.activeMotionV3 {
            duration = Double(chunk.frameCount) / Double(MotionWireV3.fps)
        } else {
            duration = vm.activeClip?.durationSeconds ?? 0
        }
        let elapsed = duration * min(1, max(0, vm.playbackProgress))
        return String(format: "%.1fs / %.1fs", elapsed, duration)
    }
}

// MARK: - 3D Finger Lab Ribbon (Bundled 55-Bone .od3m Proofs)

private struct FingerLabRibbon: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    @State private var showSparkSamples = false

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                SectionLabel("3D Finger Lab · 55-Bone v3", systemImage: "cube.transparent")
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
                if vm.isMotionV3Preview {
                    Button {
                        OpenDeafHaptics.selection()
                        vm.selectDiagnosticFixture(nil)
                    } label: {
                        Text("Exit Lab")
                            .font(OpenDeafType.monoSmall)
                            .foregroundStyle(theme.amberInk)
                    }
                    .buttonStyle(.plain)
                }
            }
            .padding(.horizontal, 4)

            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 10) {
                    ForEach(DiagnosticFixture3D.allCases) { fixture in
                        let isSelected = vm.activeDiagnosticFixture == fixture
                        Button {
                            withAnimation(.spring(response: 0.36, dampingFraction: 0.8)) {
                                vm.selectDiagnosticFixture(isSelected ? nil : fixture)
                            }
                        } label: {
                            HStack(spacing: 8) {
                                Image(systemName: fixture.systemImage)
                                    .font(.system(size: 13, weight: .semibold))
                                    .foregroundStyle(isSelected ? theme.neuralInk : theme.textSecondary)
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(fixture.shortTitle)
                                        .font(.system(size: 14, weight: .semibold))
                                        .foregroundStyle(theme.textPrimary)
                                        .lineLimit(1)
                                    Text(fixture.subtitle)
                                        .font(OpenDeafType.monoSmall)
                                        .foregroundStyle(isSelected ? theme.neuralInk : theme.textTertiary)
                                        .lineLimit(1)
                                }
                            }
                            .padding(.horizontal, 12)
                            .padding(.vertical, 9)
                            .background {
                                RoundedRectangle(cornerRadius: 15, style: .continuous)
                                    .fill(isSelected ? theme.neural.opacity(0.14) : theme.card)
                            }
                            .overlay {
                                RoundedRectangle(cornerRadius: 15, style: .continuous)
                                    .strokeBorder(
                                        isSelected ? theme.neural.opacity(0.75) : theme.stroke,
                                        lineWidth: isSelected ? 1.5 : 1)
                            }
                        }
                        .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.93, haptic: .light))
                        .accessibilityLabel("3D proof \(fixture.title)")
                        .accessibilityAddTraits(isSelected ? .isSelected : [])
                    }
                }
                .padding(.vertical, 2)
            }
            .scrollClipDisabled()
        }
        .sheet(isPresented: $showSparkSamples) {
            SparkMotionSamplePicker()
                .odPresentationChrome(theme)
        }
    }
}

private struct SparkMotionSamplePicker: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.dismiss) private var dismiss
    @State private var samples: [MotionV3SamplesResponse.Sample]?
    @State private var loadError: String?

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
                                dismiss()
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
            .navigationTitle("Spark 3D")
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
            let trackHeight: CGFloat = isDragging ? 8 : 5
            ZStack(alignment: .leading) {
                Capsule().fill(theme.stroke).frame(height: trackHeight)
                Capsule()
                    .fill(LinearGradient(colors: [tint.opacity(0.7), tint], startPoint: .leading, endPoint: .trailing))
                    .frame(width: max(trackHeight, width * clamped), height: trackHeight)
                Circle()
                    .fill(theme.isLight ? Color.white : theme.textPrimary)
                    .frame(width: isDragging ? 20 : 14, height: isDragging ? 20 : 14)
                    .shadow(color: tint.opacity(0.6), radius: isDragging ? 8 : 4)
                    .overlay(Circle().strokeBorder(tint, lineWidth: 2))
                    .offset(x: width * clamped - (isDragging ? 10 : 7))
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
            .animation(.spring(response: 0.25, dampingFraction: 0.75), value: isDragging)
        }
        .frame(height: 32)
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

// MARK: - Quick Phrases

private struct QuickPhraseRibbon: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme

    typealias QuickPhrase = (title: String, phrase: String, lang: SignLanguage, script: WrittenScript)

    private static let fallback: [QuickPhrase] = [
        ("屋企食飯", "屋企食飯", .hksl, .zhHantHK),
        ("飲水", "飲水", .hksl, .zhHantHK),
        ("落樓接你", "落樓接你", .hksl, .zhHantHK),
        ("你食咗飯未", "你食咗飯未？", .hksl, .zhHantHK),
        ("we eat dinner at home", "we eat dinner at home", .asl, .en),
    ]

    private var phrases: [QuickPhrase] {
        AppViewModel.quickFamilyPhrases.isEmpty ? Self.fallback : AppViewModel.quickFamilyPhrases
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                SectionLabel("Everyday family phrases", systemImage: "house.fill")
                Spacer()
                Text("Tap to sign")
                    .font(OpenDeafType.monoSmall)
                    .foregroundStyle(theme.textTertiary)
            }
            .padding(.horizontal, 4)

            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 10) {
                    ForEach(Array(phrases.enumerated()), id: \.offset) { _, item in
                        Button {
                            withAnimation(.spring(response: 0.4, dampingFraction: 0.8)) {
                                vm.applyQuickPhrase(item.phrase, language: item.lang, script: item.script)
                            }
                        } label: {
                            PhraseChip(title: item.title, language: item.lang, isActive: vm.inputText == item.phrase)
                        }
                        .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.92, haptic: .light))
                        .accessibilityLabel("Sign \(item.title)")
                    }
                }
                .padding(.vertical, 2)
            }
            .scrollClipDisabled()
        }
    }
}

private struct PhraseChip: View {
    var title: String
    var language: SignLanguage
    var isActive: Bool
    @Environment(\.odTheme) private var theme

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title)
                .font(.system(size: 16, weight: .semibold))
                .foregroundStyle(theme.textPrimary)
                .lineLimit(1)
            Text(language.nativeBadge)
                .font(OpenDeafType.monoSmall)
                .foregroundStyle(isActive ? theme.neuralInk : theme.textTertiary)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .background {
            RoundedRectangle(cornerRadius: 16, style: .continuous).fill(theme.card)
        }
        .overlay {
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .strokeBorder(isActive ? theme.neural.opacity(0.7) : theme.stroke, lineWidth: isActive ? 1.5 : 1)
        }
        .shadow(color: theme.shadow.opacity(0.6), radius: 8, y: 4)
    }
}

// MARK: - Composer Dock

private struct ComposerDock: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    @FocusState private var focused: Field?

    private enum Field { case caption, input }

    var body: some View {
        let tier = vm.selectedTier
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 8) {
                SectionLabel("Dad's caption", systemImage: "text.bubble.fill", tint: theme.tierInk(tier))
                Spacer()
                if vm.isPlanPending {
                    HStack(spacing: 5) {
                        ProgressView().controlSize(.mini).tint(theme.amber)
                        Text("Planning").font(OpenDeafType.monoSmall).foregroundStyle(theme.amberInk)
                    }
                    .transition(.opacity)
                }
                if vm.editedCaption != nil {
                    TagChip("Edited", systemImage: "pencil", tint: theme.textSecondary)
                }
            }

            TextField("What Dad will read…", text: captionBinding, axis: .vertical)
                .font(.system(size: 24, weight: .semibold))
                .foregroundStyle(theme.textPrimary)
                .lineLimit(1...4)
                .focused($focused, equals: .caption)
                .submitLabel(.done)
                .accessibilityLabel("Dad's caption, editable")

            if !vm.nmmTags.isEmpty || !vm.fingerspellingSpans.isEmpty {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 6) {
                        ForEach(vm.nmmTags, id: \.self) { tag in
                            TagChip(tag, systemImage: "face.smiling", tint: theme.neuralInk)
                        }
                        ForEach(vm.fingerspellingSpans, id: \.self) { span in
                            TagChip(span, systemImage: "hand.point.up.left", tint: theme.personalInk)
                        }
                    }
                }
                .scrollClipDisabled()
                .transition(.opacity)
            }

            if let suggestion = vm.llmSuggestion {
                Button {
                    OpenDeafHaptics.notification(.success)
                    withAnimation(.spring(response: 0.4, dampingFraction: 0.8)) {
                        vm.applyLlmSuggestion()
                    }
                } label: {
                    HStack(spacing: 10) {
                        Image(systemName: "sparkles")
                            .font(.system(size: 13, weight: .bold))
                            .foregroundStyle(theme.neuralInk)
                        VStack(alignment: .leading, spacing: 1) {
                            Text("CLEARER FOR DAD")
                                .font(OpenDeafType.label)
                                .tracking(0.8)
                                .foregroundStyle(theme.neuralInk)
                            Text(suggestion)
                                .font(.system(size: 15, weight: .medium))
                                .foregroundStyle(theme.textPrimary)
                                .lineLimit(2)
                                .multilineTextAlignment(.leading)
                        }
                        Spacer(minLength: 6)
                        Text("Use")
                            .font(.system(size: 13, weight: .bold))
                            .foregroundStyle(theme.inverseText)
                            .padding(.horizontal, 12)
                            .padding(.vertical, 6)
                            .background(Capsule().fill(theme.isLight ? theme.neuralInk : theme.neural))
                    }
                    .padding(10)
                    .background(RoundedRectangle(cornerRadius: 16, style: .continuous).fill(theme.neural.opacity(theme.isLight ? 0.08 : 0.1)))
                    .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).strokeBorder(theme.neural.opacity(0.35), lineWidth: 1))
                }
                .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.97, haptic: nil))
                .transition(.move(edge: .bottom).combined(with: .opacity))
            }

            Rectangle().fill(theme.stroke).frame(height: 1)

            HStack(spacing: 12) {
                inputField
                MicButton(isRecording: vm.isRecordingMic, level: vm.micAudioLevel) {
                    focused = nil
                    OpenDeafHaptics.impact(.medium)
                    vm.toggleMic()
                }
            }
        }
        .glassCard(cornerRadius: 26, padding: 16)
        .animation(.spring(response: 0.4, dampingFraction: 0.85), value: vm.llmSuggestion)
        .animation(.spring(response: 0.4, dampingFraction: 0.85), value: vm.nmmTags)
        .animation(.easeInOut(duration: 0.2), value: vm.isPlanPending)
    }

    private var captionBinding: Binding<String> {
        Binding(
            get: { vm.editedCaption ?? vm.displayCaption },
            set: { vm.updateEditedCaption($0) }
        )
    }

    private var inputBinding: Binding<String> {
        Binding(get: { vm.inputText }, set: { vm.updateText($0) })
    }

    private var inputField: some View {
        ZStack(alignment: .leading) {
            if vm.isRecordingMic {
                HStack(spacing: 10) {
                    Text("Listening…")
                        .font(.system(size: 15, weight: .semibold))
                        .foregroundStyle(theme.neuralInk)
                    AudioWaveformView(level: vm.micAudioLevel, active: true, barCount: 22)
                        .frame(height: 22)
                }
                .transition(.opacity)
            } else {
                HStack(spacing: 8) {
                    Image(systemName: "keyboard")
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(theme.textTertiary)
                    TextField("Type to sign · \(vm.spokenLanguage.displayName)", text: inputBinding)
                        .font(.system(size: 16, weight: .regular))
                        .foregroundStyle(theme.textPrimary)
                        .focused($focused, equals: .input)
                        .submitLabel(.done)
                        .onSubmit { focused = nil }
                        .accessibilityLabel("Message to sign")
                    if !vm.inputText.isEmpty {
                        Button {
                            vm.updateText("")
                        } label: {
                            Image(systemName: "xmark.circle.fill")
                                .foregroundStyle(theme.textTertiary)
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel("Clear message")
                    }
                }
                .transition(.opacity)
            }
        }
        .padding(.horizontal, 14)
        .frame(height: 50)
        .background(Capsule().fill(theme.isLight ? theme.canvasDeep : theme.canvasDeep.opacity(0.85)))
        .overlay(Capsule().strokeBorder(focused == .input ? theme.neural.opacity(0.6) : theme.stroke, lineWidth: 1))
        .animation(.easeInOut(duration: 0.2), value: vm.isRecordingMic)
        .animation(.easeInOut(duration: 0.2), value: focused)
    }
}

/// Glowing circular voice button wrapped in a live radial waveform ring.
struct MicButton: View {
    var isRecording: Bool
    var level: CGFloat
    var action: () -> Void
    @Environment(\.odTheme) private var theme

    var body: some View {
        Button(action: action) {
            ZStack {
                AudioWaveformView(level: level, active: isRecording, tint: theme.neural, style: .ring, barCount: 36)
                    .frame(width: 74, height: 74)
                    .opacity(isRecording ? 1 : 0)
                Circle()
                    .fill(isRecording ? theme.neural : theme.cardRaised)
                    .frame(width: 52, height: 52)
                    .shadow(color: theme.neural.opacity(isRecording ? 0.7 : 0.15), radius: isRecording ? 16 : 6)
                    .overlay(Circle().strokeBorder(theme.neural.opacity(isRecording ? 0 : 0.5), lineWidth: 1))
                Image(systemName: isRecording ? "stop.fill" : "mic.fill")
                    .font(.system(size: 20, weight: .semibold))
                    .foregroundStyle(isRecording ? theme.inverseText : theme.neuralInk)
                    .contentTransition(.symbolEffect(.replace))
            }
            .frame(width: 60, height: 60)
            .contentShape(Circle())
        }
        .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.9, haptic: nil))
        .animation(.spring(response: 0.35, dampingFraction: 0.7), value: isRecording)
        .accessibilityLabel(isRecording ? "Stop voice input" : "Start voice input")
    }
}

// MARK: - Giant Caption

/// Full-screen, 48pt+ caption for Dad across the table. Can flip 180° so the person opposite reads it upright.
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
                AmbientGlow(color: theme.tierColor(tier), intensity: 0.5).ignoresSafeArea()
            }

            VStack(spacing: 16) {
                HStack(spacing: 10) {
                    TierBadgePill(tier: tier, compact: false)
                    Spacer()
                    GlassIconButton(
                        systemName: "arrow.triangle.2.circlepath",
                        size: 48,
                        accessibilityLabel: flipped ? "Turn caption upright" : "Flip caption for across the table"
                    ) {
                        OpenDeafHaptics.impact(.medium)
                        withAnimation(.spring(response: 0.55, dampingFraction: 0.8)) { flipped.toggle() }
                    }
                    GlassIconButton(systemName: "xmark", size: 48, accessibilityLabel: "Close") {
                        dismiss()
                    }
                }

                GeometryReader { proxy in
                    ScrollView {
                        Text(caption.isEmpty ? "…" : caption)
                            .font(.system(size: 56, weight: .bold))
                            .minimumScaleFactor(0.86)
                            .foregroundStyle(theme.textPrimary)
                            .multilineTextAlignment(.center)
                            .lineSpacing(6)
                            .frame(maxWidth: .infinity, minHeight: proxy.size.height)
                            .textSelection(.enabled)
                    }
                    .scrollBounceBehavior(.basedOnSize)
                }
                .rotationEffect(.degrees(flipped ? 180 : 0))

                if tier == .blockedHighStakes {
                    Label("Safety guardrail · confirm with a human interpreter", systemImage: "shield.lefthalf.filled")
                        .font(.system(size: 15, weight: .bold))
                        .foregroundStyle(theme.crimsonInk)
                } else {
                    Text(flipped ? "Flipped for across the table" : "Turn the phone toward Dad")
                        .font(OpenDeafType.mono)
                        .foregroundStyle(theme.textTertiary)
                }
            }
            .padding(20)
        }
        .onAppear { UIApplication.shared.isIdleTimerDisabled = true }
        .onDisappear { UIApplication.shared.isIdleTimerDisabled = false }
        .statusBarHidden()
    }
}

// MARK: - Presentation chrome

extension View {
    /// Re-applies theme + color scheme to modal presentations so sheets always match the app.
    func odPresentationChrome(_ theme: OpenDeafTheme) -> some View {
        self
            .environment(\.odTheme, theme)
            .preferredColorScheme(theme.isLight ? .light : .dark)
            .presentationBackground(theme.canvas)
    }
}
