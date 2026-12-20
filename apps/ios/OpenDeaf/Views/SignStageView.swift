import SwiftUI
import UIKit

struct SignStageView: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    @State private var sheet: Panel?
    @State private var caption: String?
    @State private var camera = false
    @State private var draft = ""
    @FocusState private var focused: Bool

    private enum Panel: Int, Identifiable {
        case settings, engine, document, studio, queue, export, lab
        var id: Int { rawValue }
    }

    private var l: L10n { vm.l10n }
    private var hasContent: Bool {
        !vm.activeCaptionText.isEmpty || vm.hasPlayableMotion || !vm.queuedItems.isEmpty || vm.isGeneratingNeural
    }

    var body: some View {
        VStack(spacing: 0) {
            StageHUD(openEngine: { open(.engine) }, openSettings: { open(.settings) })
                .padding(.horizontal, 12)
                .padding(.top, 5)

            stage
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .contentShape(Rectangle())
                .simultaneousGesture(TapGesture().onEnded { focused = false }, isEnabled: focused)
                .overlay(alignment: .topTrailing) { tools }

            VStack(spacing: 10) {
                if hasContent {
                    PlaybackCard(compact: focused, showQueue: { open(.queue) },
                                 expand: { caption = vm.activeCaptionText }, export: { open(.export) })
                } else if !focused && !vm.isRecordingMic {
                    welcome
                }
                if vm.isRecordingMic { ListeningStrip(monitor: vm.playbackMonitor) }
                Composer(text: $draft, focused: $focused, document: { open(.document) })
            }
            .padding(.horizontal, OpenDeafLayout.gutter)
            .padding(.bottom, 6)
            .fixedSize(horizontal: false, vertical: true)
        }
        .frame(maxWidth: OpenDeafLayout.contentMaxWidth)
        .background {
            RadialGradient(colors: [theme.stageGlow, theme.canvas], center: UnitPoint(x: 0.5, y: 0.39),
                           startRadius: 30, endRadius: 390).ignoresSafeArea()
        }
        .sheet(item: $sheet) { panel in
            panelContent(panel)
                .environmentObject(vm)
                .environment(\.odLang, vm.appLanguage)
                .environment(\.locale, Locale(identifier: vm.appLanguage.rawValue))
                .odPresentationChrome(theme)
                .presentationDragIndicator(.visible)
                .presentationCornerRadius(28)
        }
        .fullScreenCover(isPresented: $camera) {
            CameraModalContainer(onClose: { camera = false }).odPresentationChrome(theme)
        }
        .fullScreenCover(isPresented: Binding(get: { caption != nil }, set: { if !$0 { caption = nil } })) {
            GiantCaptionView(caption: caption ?? "", tier: vm.selectedTier).odPresentationChrome(theme)
        }
        #if DEBUG && targetEnvironment(simulator)
        .task {
            guard let scene = vm.debugPreviewSheetRequested else { return }
            if scene.hasPrefix("settings_") { sheet = .settings }
            if scene == "document" { sheet = .document }
            if scene == "settings_live" {
                do { try await Task.sleep(for: .seconds(6)) } catch { return }
                vm.setAppLanguage(.en)
            }
        }
        #endif
    }

    private func open(_ panel: Panel) {
        focused = false
        sheet = panel
    }

    @ViewBuilder private func panelContent(_ panel: Panel) -> some View {
        switch panel {
        case .document: DocumentTranslatorSheet()
        case .export: SignExportSheet()
        case .lab: DeveloperLabSheet { sheet = nil }
        case .queue:
            SignQueueSheet()
                .presentationDetents([.medium, .large])
        case .settings, .engine, .studio:
            NavigationStack {
                Group {
                    switch panel {
                    case .settings: SettingsSheetView(onOpenDeveloperLab: { sheet = .lab })
                    case .engine: EngineSettingsView()
                    default: PersonalStudioView()
                    }
                }
                .navigationTitle(panel == .settings ? l.settingsTitle : panel == .engine ? l.modelPickerTitle : l.savedPhrasesTitle)
                .navigationBarTitleDisplayMode(.inline)
                .toolbar {
                    ToolbarItem(placement: .confirmationAction) {
                        Button(l.done) { sheet = nil }.foregroundStyle(theme.neuralInk)
                    }
                }
            }
            .presentationDetents(panel == .engine ? [.medium, .large] : [.large])
        }
    }

    private var stage: some View {
        let token = vm.playbackGeneration
        let covered = sheet == .settings || sheet == .engine || sheet == .document || camera || caption != nil
        return VRMAvatarStageView(
            clip: vm.activeClip, motion: vm.activeMotionV3, playbackToken: token, isStageOccluded: covered,
            isPlaying: $vm.isPlaying, speed: vm.playbackSpeed,
            progress: Binding(get: { vm.playbackProgress }, set: { value in
                if let token { vm.recordProgress(value, generation: token) }
                else if vm.playbackGeneration == nil { vm.playbackProgress = value }
            }), isLightSurface: theme.isLight,
            customVrmURL: vm.customVrmURL, orbit: vm.stageOrbit, loopMotionV3: vm.isMotionV3Preview,
            exportBridge: vm.stageExportBridge, onReady: vm.playbackReady(generation:),
            onFinish: { generation, reason in
                if reason == .displayedEnd { vm.playbackDisplayedEnd(generation: generation) }
                else { vm.finishPlayback(generation: generation, reason: reason) }
            }
        )
        .mask(LinearGradient(stops: [.init(color: .black, location: 0.85), .init(color: .clear, location: 1)],
                             startPoint: .top, endPoint: .bottom))
        .accessibilityElement()
        .accessibilityLabel(l.digitalSignerLabel)
        .accessibilityHint(l.t("拖動旋轉，雙指縮放，點兩下重設。", "拖动旋转，双指缩放，轻点两下重置。", "Drag to rotate, pinch to zoom, double-tap to reset."))
        .accessibilityAction(named: l.resetViewTitle) { vm.stageOrbit.present() }
        .overlay(alignment: .topLeading) {
            if vm.stageOrbit.readout.showsReset {
                Button { vm.stageOrbit.present() } label: {
                    Label(vm.stageOrbit.readout.detail, systemImage: "arrow.counterclockwise")
                        .font(.footnote.bold()).padding(12)
                }.accessibilityLabel(l.resetViewTitle)
            } else if vm.isMotionV3Preview {
                Button(l.close) { vm.selectDiagnosticFixture(nil) }.padding(12)
            }
        }
    }

    private var tools: some View {
        Menu {
            Button(l.savedPhrasesTitle, systemImage: "books.vertical") { open(.studio) }
            Button(l.cameraCaptureTitle, systemImage: "video") {
                focused = false
                vm.stopMicListening(flushTail: true)
                camera = true
            }
            Button(l.resetViewTitle, systemImage: "rotate.3d") { vm.stageOrbit.present() }
            if hasContent {
                Button(l.clearStageTitle, systemImage: "trash", role: .destructive) { vm.clearStage() }
            }
        } label: {
            HStack(spacing: 6) {
                Text(vm.signLanguage == .family ? l.t("家庭", "家庭", "Family") : vm.signLanguage.nativeBadge)
                    .font(.system(size: 12, weight: .semibold))
                Image(systemName: "ellipsis").font(.system(size: 14, weight: .semibold))
            }
            .foregroundStyle(theme.textSecondary).padding(.horizontal, 8).frame(height: 44)
        }
        .accessibilityLabel(l.openToolsA11y)
        .padding(.trailing, 12)
    }

    private var welcome: some View {
        VStack(spacing: 8) {
            Text(l.stageWelcomePrimary).font(.callout.weight(.semibold)).foregroundStyle(theme.textPrimary)
            Text(vm.sessionMode == .normal ? l.stageWelcomeSubtitleNormal : l.stageWelcomeSubtitleContinuous)
                .font(.footnote).foregroundStyle(theme.textSecondary)
            HStack(spacing: 7) {
                ForEach(l.quickPhrases.prefix(l.language == .en ? 2 : 3), id: \.title) { item in
                    Button(item.title) { vm.applyQuickPhrase(item.phrase, language: item.lang, script: item.script) }
                        .lineLimit(1).minimumScaleFactor(0.86)
                        .frame(maxWidth: .infinity, minHeight: 42)
                        .background(theme.cardRaised, in: Capsule())
                }
                Menu {
                    ForEach(l.quickPhrases, id: \.title) { item in
                        Button(item.title) { vm.applyQuickPhrase(item.phrase, language: item.lang, script: item.script) }
                    }
                } label: {
                    Image(systemName: "ellipsis").frame(width: 44, height: 44)
                        .background(theme.cardRaised, in: Circle())
                }.accessibilityLabel(l.t("更多常用語", "更多常用语", "More phrases"))
            }
            .font(.system(size: 14, weight: .medium)).foregroundStyle(theme.textPrimary)
            .buttonStyle(TactileSpringButtonStyle())
        }
        .multilineTextAlignment(.center)
    }
}

private struct StageHUD: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    @AppStorage(SignerAvatar.defaultsKey) private var avatar: SignerAvatar = .sam
    let openEngine: () -> Void
    let openSettings: () -> Void

    var body: some View {
        let l = vm.l10n
        let local = vm.activeEngineMode == .onDevice
        HStack(spacing: 7) {
            Button(action: openEngine) {
                HStack(spacing: 5) {
                    Image(systemName: local ? "cpu" : "sparkles").foregroundStyle(theme.neuralInk)
                    Text(local ? l.engineOfflinePill : l.engineSparkPill)
                }
                .font(.system(size: 13, weight: .semibold))
                .padding(.horizontal, 8).frame(height: 38).background(theme.cardRaised, in: Capsule())
                .frame(height: 44)
            }
            .accessibilityHint(l.modelPickerTitle)
            HStack(spacing: 0) {
                ForEach(SigningSessionMode.allCases) { mode in
                    let selected = mode == vm.sessionMode
                    Button {
                        guard !selected else { return }
                        withAnimation(.easeInOut(duration: 0.2)) { vm.setSessionMode(mode) }
                    } label: {
                        Text(mode == .normal ? l.modeNormalShort : l.modeContinuousShort)
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(selected ? theme.inverseText : theme.textSecondary)
                            .frame(maxWidth: .infinity, minHeight: 34)
                            .background(selected ? theme.actionFill : .clear, in: Capsule())
                            .frame(height: 44).contentShape(Rectangle())
                    }
                    .accessibilityLabel(l.sessionModeA11y(mode))
                    .accessibilityAddTraits(selected ? .isSelected : [])
                }
            }
            .padding(.horizontal, 3)
            .background { Capsule().fill(theme.cardRaised).frame(height: 40) }
            Button {
                if vm.customVrmURL == nil { avatar = avatar.next } else { openSettings() }
            } label: {
                HStack(spacing: 5) {
                    Text(vm.customVrmURL == nil ? avatar.displayName : "VRM")
                    Image(systemName: "arrow.left.arrow.right").font(.caption2.bold()).foregroundStyle(theme.neuralInk)
                }
                .font(.system(size: 13, weight: .semibold))
                .padding(.horizontal, 8).frame(height: 38).background(theme.cardRaised, in: Capsule())
                .frame(height: 44)
            }
            .accessibilityLabel(vm.customVrmURL == nil ? l.switchAvatarA11y(avatar.displayName, next: avatar.next.displayName) : l.resetCustomVRMHint)
            Button(action: openSettings) {
                Image(systemName: "gearshape").font(.system(size: 20, weight: .medium)).frame(width: 44, height: 44)
            }.accessibilityLabel(l.openSettingsA11y)
        }
        .lineLimit(1)
        .minimumScaleFactor(0.82)
        .foregroundStyle(theme.textPrimary)
        .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.95, haptic: .light))
    }
}

private struct PlaybackCard: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    let compact: Bool
    let showQueue: () -> Void
    let expand: () -> Void
    let export: () -> Void
    private var l: L10n { vm.l10n }

    private var status: String {
        if vm.isPlanPending || vm.isGeneratingNeural {
            if vm.activeEngineMode == .onDevice && vm.offlineBundleManager.isBusy {
                return l.t("載入 0.8B 中…", "正在加载 0.8B…", "Loading 0.8B…")
            }
            return l.signingStatus
        }
        if !vm.hasPlayableMotion { return l.t("文字字幕", "文字字幕", "Caption only") }
        if vm.isPlaying { return l.nowSigningLabel }
        return vm.playbackProgress >= 1 ? l.t("播放完畢", "播放完毕", "Finished") : l.t("已暫停", "已暂停", "Paused")
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack {
                Label(status, systemImage: vm.isPlaying ? "hand.wave.fill" : "captions.bubble")
                    .font(.system(size: 13, weight: .semibold)).foregroundStyle(theme.neuralInk)
                Spacer()
                Button(action: showQueue) {
                    HStack(spacing: 6) {
                        Image(systemName: "text.line.first.and.arrowtriangle.forward")
                        Text(vm.totalQueuedCount == 0 ? l.t("佇列", "队列", "Queue") : l.queuedBadgeText(count: vm.totalQueuedCount))
                    }
                    .font(.system(size: 13, weight: .semibold)).padding(.horizontal, 10).frame(height: 30)
                    .background(theme.cardRaised, in: Capsule()).frame(height: 38)
                }.accessibilityHint(l.queueSheetTitle)
            }
            Button(action: expand) {
                HStack {
                    Text(vm.activeCaptionText).font(.system(size: 21, weight: .semibold))
                        .multilineTextAlignment(.leading).lineLimit(compact ? 1 : 3)
                    Spacer(minLength: 4)
                    Image(systemName: "arrow.up.left.and.arrow.down.right").font(.footnote).foregroundStyle(theme.textTertiary)
                }.contentShape(Rectangle())
            }.accessibilityHint(l.expandCaptionA11y)
            if let next = vm.upNextText, !compact {
                HStack(spacing: 8) {
                    Text(l.upNextLabel).fontWeight(.semibold).foregroundStyle(theme.textTertiary)
                    Text(next).foregroundStyle(theme.textSecondary).lineLimit(1)
                }.font(.subheadline).padding(.top, 3)
            }
            if vm.selectedTier == .composedPreview && !compact {
                Text(l.t("示意動作，請核對字幕。", "示意动作，请核对字幕。", "Illustrative motion. Check the caption."))
                    .font(.footnote).foregroundStyle(theme.textSecondary)
            }
            if vm.showsCriticalDetailsNotice || vm.selectedTier == .blockedHighStakes {
                Label(vm.showsCriticalDetailsNotice ? l.criticalDetailsFootnote : l.strictGuardrailBannerSub,
                      systemImage: "exclamationmark.shield.fill")
                    .font(.footnote.weight(.medium)).foregroundStyle(theme.amberInk)
                    .fixedSize(horizontal: false, vertical: true).padding(.top, 4)
            }
            if vm.hasPlayableMotion {
                HStack(spacing: 3) {
                    Button(action: vm.togglePlayback) {
                        Image(systemName: vm.isPlaying ? "pause.fill" : "play.fill")
                            .foregroundStyle(theme.inverseText).frame(width: 38, height: 38)
                            .background(theme.actionFill, in: Circle())
                    }.accessibilityLabel(vm.isPlaying ? l.pauseA11y : l.playA11y)
                    StageProgressBar(monitor: vm.playbackMonitor)
                        .tint(theme.actionFill).padding(.horizontal, 10).accessibilityLabel(l.position)
                    Button(action: vm.replayCurrentClip) {
                        Image(systemName: "arrow.counterclockwise").frame(width: 44, height: 44)
                    }.accessibilityLabel(l.replayButton)
                    Button(action: vm.cyclePlaybackSpeed) {
                        Text(vm.playbackSpeed.label).font(.system(size: 14, weight: .semibold, design: .rounded))
                            .frame(width: 62, height: 32).background(theme.cardRaised, in: Capsule()).frame(height: 44)
                    }.accessibilityLabel(l.speedA11y(vm.playbackSpeed))
                    Button(action: export) {
                        Image(systemName: "square.and.arrow.up").frame(width: 44, height: 44)
                    }.accessibilityLabel(l.exportA11y)
                }.font(.system(size: 17, weight: .semibold)).padding(.top, 6)
            }
        }
        .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.96, haptic: .light))
        .foregroundStyle(theme.textPrimary)
        .padding(.horizontal, 16).padding(.vertical, 10)
        .glassCard(cornerRadius: 24, padding: 0)
    }
}

private struct SignQueueSheet: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        let l = vm.l10n
        NavigationStack {
            List {
                if !vm.activeCaptionText.isEmpty {
                    Section(vm.isPlaying ? l.nowSigningLabel : l.t("目前句子", "当前句子", "Current phrase")) {
                        Text(vm.activeCaptionText)
                        HStack {
                            Button(l.replayButton, systemImage: "arrow.counterclockwise", action: vm.replayCurrentClip)
                                .disabled(!vm.hasPlayableMotion)
                            Spacer()
                            Button(l.skipButton, systemImage: "forward.end.fill", action: vm.skipToNextQueuedSign)
                                .disabled(vm.queuedItems.isEmpty)
                        }.buttonStyle(.borderless)
                    }
                }
                Section(l.upNextLabel) {
                    if vm.queuedItems.isEmpty {
                        Text(l.queueEmptyTitle).foregroundStyle(theme.textSecondary)
                    }
                    ForEach(vm.queuedItems) { item in
                        HStack {
                            Text(item.text)
                            Spacer()
                            Button { vm.removeQueuedItem(id: item.id) } label: {
                                Image(systemName: "minus.circle").frame(width: 44, height: 44)
                            }.buttonStyle(.borderless).accessibilityLabel(l.removeItemA11y)
                        }
                    }
                    if !vm.queuedItems.isEmpty {
                        Button(l.clearQueueButton, role: .destructive, action: vm.clearSignQueue)
                    }
                }
            }
            .scrollContentBackground(.hidden).background(theme.canvas)
            .navigationTitle(l.queueSheetTitle).navigationBarTitleDisplayMode(.inline)
            .toolbar { Button(l.done) { dismiss() } }
        }
    }
}

private struct StageProgressBar: View {
    @ObservedObject var monitor: StagePlaybackMonitor

    var body: some View {
        ProgressView(value: monitor.progress)
    }
}

private struct ListeningStrip: View {
    @ObservedObject var monitor: StagePlaybackMonitor
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme

    var body: some View {
        let l = vm.l10n
        let live = vm.sessionMode == .continuous
        HStack(spacing: 8) {
            AudioWaveformView(level: monitor.audioLevel, active: true, tint: theme.personalInk, barCount: 7)
                .frame(width: 25, height: 18).accessibilityHidden(true)
            Text(live ? l.liveListeningLabel : l.normalListeningLabel)
                .font(.system(size: 13, weight: .semibold)).foregroundStyle(theme.personalInk)
                .layoutPriority(1)
            Text(vm.liveTranscriptPreview.isEmpty ? (live ? l.continuousListeningHint : l.tapStopWhenDone) : vm.liveTranscriptPreview)
                .font(.subheadline).foregroundStyle(theme.textSecondary)
                .lineLimit(2).truncationMode(.head)
            Spacer(minLength: 0)
        }.padding(.horizontal, 8).accessibilityElement(children: .combine)
    }
}

private struct Composer: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    @Binding var text: String
    var focused: FocusState<Bool>.Binding
    let document: () -> Void

    var body: some View {
        let l = vm.l10n
        let live = vm.sessionMode == .continuous
        let empty = text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        HStack(spacing: 2) {
            ScanPhotoButton { result, spark in vm.submitScan(result, allowSpark: spark) }
            Button(action: document) {
                Image(systemName: "doc.text").frame(width: 42, height: 44)
            }.accessibilityLabel(l.openDocButtonA11y)
            let placeholder = live ? l.composerPlaceholderContinuous : l.composerPlaceholderNormal
            TextField(placeholder, text: $text, prompt: Text(placeholder).foregroundColor(theme.textTertiary))
                .font(.system(size: 16)).focused(focused)
                .padding(.horizontal, 6).submitLabel(.send)
                .onSubmit(send)
            Button { focused.wrappedValue = false; vm.toggleMic() } label: {
                Image(systemName: vm.isRecordingMic ? "stop.fill" : "mic.fill")
                    .foregroundStyle(vm.isRecordingMic ? theme.personalInk : theme.textPrimary)
                    .frame(width: 36, height: 36).background(theme.cardRaised, in: Circle())
                    .overlay {
                        if live && vm.isRecordingMic { LivePulseRing(color: theme.personalInk, isRecording: true, size: 36) }
                    }
                    .frame(width: 46, height: 44)
            }
            .accessibilityLabel(vm.isRecordingMic ? l.stopMicA11y : live ? l.startMicContinuousA11y : l.startMicNormalA11y)
            Button(action: send) {
                Image(systemName: "arrow.up").font(.system(size: 18, weight: .bold))
                    .foregroundStyle(empty ? theme.textTertiary : theme.inverseText)
                    .frame(width: 38, height: 38).background(empty ? theme.cardRaised : theme.actionFill, in: Circle())
                    .frame(width: 44, height: 44)
            }.disabled(empty).accessibilityLabel(l.sendPhraseA11y)
        }
        .font(.system(size: 18, weight: .medium))
        .foregroundStyle(theme.textPrimary)
        .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.92, haptic: .light))
        .glassCard(cornerRadius: 29, padding: 7)
    }

    private func send() {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        text = ""
        if vm.sessionMode == .normal { focused.wrappedValue = false }
        vm.submitPhrase(trimmed)
    }
}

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
            .navigationTitle(vm.l10n.developerLabTitle)
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button(vm.l10n.done) { dismiss() }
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
                SectionLabel(vm.l10n.t("55 骨骼測試", "55 骨骼测试", "55-Bone Finger Lab"), systemImage: "cube.transparent")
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

            Text(vm.l10n.t("選擇動作，在舞台預覽。", "选择动作，在舞台预览。", "Select a 30 Hz clip to preview it on stage."))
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
                                Text(vm.l10n.fixtureName(fixture))
                                    .font(.system(size: 13.5, weight: .semibold))
                                    .foregroundStyle(theme.textPrimary)
                                Text("30 Hz · VRM")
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
                        Label(vm.l10n.t("視角", "视角", "Camera") + " \(vm.stageOrbit.readout.degrees)°", systemImage: "rotate.3d")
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
                        Text(vm.l10n.t("退出預覽", "退出预览", "Exit preview"))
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
            SectionLabel(vm.l10n.t("核驗回執", "核验回执", "Verification Receipt"), systemImage: "checkmark.seal")

            if let receipt = vm.activeCivicReceipt {
                HStack(spacing: 8) {
                    Image(systemName: receipt.verificationPassed ? "checkmark.seal.fill" : "exclamationmark.triangle.fill")
                        .foregroundStyle(receipt.verificationPassed ? theme.personalInk : theme.amberInk)
                    Text(receipt.bendLawsVerified ? "Bend 10/10 ✓" : vm.l10n.t("政務回執", "政务回执", "Civic receipt"))
                        .font(.system(size: 13, weight: .bold, design: .monospaced))
                        .foregroundStyle(theme.textPrimary)
                    Text("\(Int((receipt.anchorCoverage * 100).rounded()))% " + vm.l10n.t("詞庫", "词库", "coverage") + " · \(receipt.droppedTokenCount) " + vm.l10n.t("丟詞", "丢词", "dropped"))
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
                Text(vm.l10n.t("使用 Spark Pro 打手語後，即可查看回執和詞庫覆蓋率。", "使用 Spark Pro 打手语后即可查看回执和词库覆盖率。", "Sign with Spark Pro to see verification, coverage, and gloss alignment."))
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
                SectionLabel(vm.l10n.t("連線狀態", "连接状态", "Bridge status"), systemImage: "antenna.radiowaves.left.and.right")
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
                        vm.l10n.t("未能載入 Spark 範例", "无法加载 Spark 示例", "Couldn’t load Spark samples"), systemImage: "bolt.slash",
                        description: Text(loadError))
                } else if let samples {
                    if samples.isEmpty {
                        ContentUnavailableView(vm.l10n.t("沒有 Spark 範例", "暂无 Spark 示例", "No Spark samples"), systemImage: "cube.transparent")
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
                    ProgressView(vm.l10n.loadingEllipsis)
                }
            }
            .navigationTitle(vm.l10n.t("Spark 3D 範例", "Spark 3D 示例", "Spark 3D Samples"))
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button(vm.l10n.done) { dismiss() }
                }
            }
        }
        .task {
            do {
                samples = try await vm.fetchMotionV3Samples()
            } catch {
                if !Task.isCancelled { loadError = vm.l10n.errCantReachSpark }
            }
        }
    }
}

// MARK: - Camera Full-Screen Modal Wrapper

private struct CameraModalContainer: View {
    @Environment(\.odLang) private var language
    private var l: L10n { L10n(language) }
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
                .accessibilityLabel(l.t("關閉相機", "关闭相机", "Close camera"))
            }
    }
}

struct TimelineScrubber: View {
    @Environment(\.odLang) private var language
    private var l: L10n { L10n(language) }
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
        .accessibilityLabel(l.position)
        .accessibilityValue("\(Int((progress * 100).rounded()))%")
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
    @Environment(\.odLang) private var language
    private var l: L10n { L10n(language) }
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
                        accessibilityLabel: flipped ? l.t("轉正字幕", "转正字幕", "Turn caption upright") : l.t("旋轉字幕", "旋转字幕", "Flip caption")
                    ) {
                        OpenDeafHaptics.impact(.medium)
                        withAnimation(.spring(response: 0.5, dampingFraction: 0.82)) { flipped.toggle() }
                    }
                    GlassIconButton(systemName: "xmark", size: 46, accessibilityLabel: l.close) {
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

                Text(flipped ? l.flippedCaptionHint : l.uprightCaptionHint)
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
