import SwiftUI
import UniformTypeIdentifiers

struct SettingsSheetView: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    @Environment(\.odLang) private var lang

    var onOpenDeveloperLab: (() -> Void)? = nil

    private var l: L10n { L10n(lang) }

    var body: some View {
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 14) {
                LanguageAndSpeechCard()
                SigningModeAndSpeedCard()
                EngineSettingsCard()
                PreferencesCard()
                TrustAndSafetyCard(strictGuardrail: $vm.strictGuardrailEnabled)

                if let onOpenDeveloperLab {
                    Button {
                        OpenDeafHaptics.selection()
                        onOpenDeveloperLab()
                    } label: {
                        HStack(spacing: 12) {
                            Image(systemName: "wrench.and.screwdriver.fill")
                                .font(.system(size: 15, weight: .semibold))
                                .foregroundStyle(theme.textSecondary)
                                .frame(width: 34, height: 34)
                                .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(theme.cardRaised))
                            VStack(alignment: .leading, spacing: 2) {
                                Text(l.developerLabTitle)
                                    .font(.system(size: 15.5, weight: .semibold))
                                    .foregroundStyle(theme.textPrimary)
                                Text(l.developerLabSubtitle)
                                    .font(.system(size: 12.5))
                                    .foregroundStyle(theme.textSecondary)
                                    .lineLimit(2)
                            }
                            Spacer()
                            Image(systemName: "chevron.right")
                                .font(.system(size: 12, weight: .semibold))
                                .foregroundStyle(theme.textTertiary)
                        }
                        .settingsCard(cornerRadius: 20, padding: 14)
                    }
                    .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.98, haptic: nil))
                }

                Text(versionText)
                    .font(OpenDeafType.monoSmall)
                    .foregroundStyle(theme.textTertiary)
                    .frame(maxWidth: .infinity)
                    .padding(.top, 6)
            }
            .padding(.horizontal, OpenDeafLayout.gutter)
            .padding(.top, 10)
            .padding(.bottom, OpenDeafLayout.tabBarClearance)
            .frame(maxWidth: OpenDeafLayout.contentMaxWidth)
            .frame(maxWidth: .infinity)
        }
        .background(theme.canvas.ignoresSafeArea())
        .scrollDismissesKeyboard(.interactively)
    }

    private var versionText: String {
        let info = Bundle.main.infoDictionary
        let version = info?["CFBundleShortVersionString"] as? String ?? "0.2.0"
        let build = info?["CFBundleVersion"] as? String ?? "1"
        return "OpenDeaf iOS · v\(version) (\(build))"
    }
}

// MARK: - 1. Language & Speech Input (Top Card)

private struct LanguageAndSpeechCard: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    @Environment(\.odLang) private var lang

    private var l: L10n { L10n(lang) }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            VStack(alignment: .leading, spacing: 8) {
                SectionLabel(l.appLanguageLabel, systemImage: "globe")
                    .foregroundStyle(theme.textPrimary)
                PillSegmentedControl(
                    items: AppLanguage.allCases,
                    selection: vm.appLanguage,
                    tint: theme.neural,
                    title: { $0.nativeName },
                    onSelect: { next in
                        vm.setAppLanguage(next)
                    }
                )
            }

            Rectangle().fill(theme.stroke).frame(height: 0.75)

            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 6) {
                    SectionLabel(l.speechInputLanguageLabel, systemImage: "waveform")
                        .foregroundStyle(theme.textPrimary)
                    Spacer()
                }

                PillSegmentedControl(
                    items: SpokenLanguage.allCases,
                    selection: vm.spokenLanguage,
                    tint: theme.neural,
                    title: { l.spokenLanguageShort($0) },
                    subtitle: { l.spokenLanguageSubtitle($0) },
                    onSelect: vm.selectSpokenLanguage
                )

                Text(l.speechInputHint)
                    .font(.system(size: 12))
                    .foregroundStyle(theme.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .settingsCard(cornerRadius: 22, padding: 16)
    }
}

// MARK: - 2. Signing Session Mode & Speed

private struct SigningModeAndSpeedCard: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    @Environment(\.odLang) private var lang

    private var l: L10n { L10n(lang) }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            SignerPicker()

            VStack(alignment: .leading, spacing: 8) {
                SectionLabel(l.defaultModeLabel, systemImage: "bubble.left.and.bubble.right")
                    .foregroundStyle(theme.textPrimary)

                PillSegmentedControl(
                    items: SigningSessionMode.allCases,
                    selection: vm.sessionMode,
                    tint: vm.sessionMode == .continuous ? theme.personal : theme.neural,
                    title: { $0 == .normal ? l.modeNormalShort : l.modeContinuousShort },
                    onSelect: vm.setSessionMode
                )

                Text(vm.sessionMode == .normal ? l.normalModeDesc : l.continuousModeDesc)
                    .font(.system(size: 12.5))
                    .foregroundStyle(theme.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }

            Rectangle().fill(theme.stroke).frame(height: 0.75)

            VStack(alignment: .leading, spacing: 8) {
                SectionLabel(l.signingSpeedLabel, systemImage: "speedometer")
                    .foregroundStyle(theme.textPrimary)

                PillSegmentedControl(
                    items: PlaybackSpeed.allCases,
                    selection: vm.playbackSpeed,
                    tint: theme.neural,
                    title: { $0.label },
                    subtitle: { l.speedDescriptor($0) },
                    onSelect: vm.setPlaybackSpeed
                )
            }
        }
        .settingsCard(cornerRadius: 22, padding: 16)
    }
}

struct EngineSettingsView: View {
    @Environment(\.odTheme) private var theme
    var body: some View {
        ScrollView {
            EngineSettingsCard().padding(OpenDeafLayout.gutter)
        }
        .background(theme.canvas)
    }
}

private struct EngineSettingsCard: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme

    var body: some View {
        let l = vm.l10n
        VStack(alignment: .leading, spacing: 12) {
            SectionLabel(l.modelPickerTitle, systemImage: "cpu")
            PillSegmentedControl(
                items: [AppViewModel.ActiveEngineMode.onDevice, .sparkPro],
                selection: vm.activeEngineMode,
                title: { $0 == .onDevice ? l.engineOfflinePill : "Spark 35B Pro" },
                onSelect: { next in
                    if next == .onDevice { vm.selectOnDeviceEngine() }
                    else { vm.selectSparkProEngine() }
                }
            )
            if vm.activeEngineMode == .onDevice {
                OfflineRuntimeSettingsCard()
            } else {
                ServerCard()
            }
            Label(vm.activeEngineMode == .onDevice ? l.privateEngine : l.remoteEngine, systemImage: "lock.shield")
                .font(.footnote).foregroundStyle(theme.textSecondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .settingsCard()
    }
}

// MARK: - 3. On-Device 0.8B Offline Runtime

private struct OfflineRuntimeSettingsCard: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    @Environment(\.odLang) private var lang

    private var manager: OfflineBundleManager { vm.offlineBundleManager }
    private var l: L10n { L10n(lang) }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Text(l.t("本機模型包", "本机模型包", "Local model bundle")).font(.subheadline.weight(.medium))
                    .lineLimit(1)
                Spacer()
                bundleStatusChip
            }

            if let bundle = manager.activeBundle, let budget = bundle.manifest?.diskBudget {
                HStack(spacing: 8) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(bundle.name)
                            .font(.system(size: 14, weight: .semibold))
                            .foregroundStyle(theme.textPrimary)
                        Text("\(bundle.runtimeFormatLabel) · \(String(format: "%.0f MB", budget.totalBundleMb))")
                            .font(OpenDeafType.monoSmall)
                            .foregroundStyle(theme.textTertiary)
                    }
                    Spacer()
                    if bundle.isVerified {
                        TagChip("SHA-256 ✓", systemImage: "checkmark.seal.fill", tint: theme.personalInk)
                    }
                }
                .padding(10)
                .background(RoundedRectangle(cornerRadius: 14, style: .continuous).fill(theme.cardRaised))
            } else {
                Text(l.bundlePlaceHint)
                    .font(.system(size: 12.5))
                    .foregroundStyle(theme.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }

            runtimeStatus.font(.footnote).foregroundStyle(theme.textSecondary)

            HStack(spacing: 8) {
                Button {
                    OpenDeafHaptics.selection()
                    manager.scanInstalledBundles(forceVerification: true)
                } label: {
                    Label(manager.activeBundle == nil ? l.scanBundles : l.t("重新驗證", "重新验证", "Re-verify"),
                          systemImage: "magnifyingglass")
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(theme.textPrimary)
                        .padding(.horizontal, 12)
                        .frame(height: 36)
                        .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(theme.cardRaised))
                        .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous).strokeBorder(theme.stroke, lineWidth: 0.75))
                }
                .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.96, haptic: nil))
                .disabled(manager.isBusy)

                if manager.canSynthesizeOffline {
                    Button {
                        OpenDeafHaptics.impact(.light)
                        Task { await manager.loadActiveBundleCoreMLModels(reload: true) }
                    } label: {
                        HStack(spacing: 6) {
                            if manager.isBusy {
                                ProgressView().controlSize(.mini)
                            } else {
                                Image(systemName: "bolt.fill")
                            }
                            Text(manager.isBusy ? l.loadingEllipsis : (manager.coreMLState.isReady ? l.reloadCoreML : l.loadCoreML))
                        }
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(theme.personalInk)
                        .padding(.horizontal, 12)
                        .frame(height: 36)
                        .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(theme.personal.opacity(0.14)))
                        .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous).strokeBorder(theme.personal.opacity(0.35), lineWidth: 0.75))
                    }
                    .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.96, haptic: nil))
                    .disabled(manager.isBusy)
                }
                Spacer(minLength: 0)
            }
        }
    }

    @ViewBuilder
    private var runtimeStatus: some View {
        switch manager.coreMLState {
        case .loading:
            Text(l.t("正在載入動作解碼器及詞庫…", "正在加载动作解码器和词库…", "Loading motion decoder and lexicon…"))
        case .ready:
            Text(l.t("已就緒", "已就绪", "Ready") + String(format: " · %.0f ms", manager.loadDurationMs))
                .monospacedDigit()
        case .unavailable(let reason):
            Text(l.t("載入失敗", "加载失败", "Load failed") + " · " + reason)
                .foregroundStyle(theme.crimsonInk).fixedSize(horizontal: false, vertical: true)
        case .notLoaded:
            if case .invalid(let reason) = manager.verificationState {
                Text(reason).foregroundStyle(theme.crimsonInk)
            }
        }
    }

    @ViewBuilder
    private var bundleStatusChip: some View {
        switch manager.verificationState {
        case .notInstalled:
            TagChip(l.bundleNotInstalled, systemImage: "shippingbox", tint: theme.textTertiary)
        case .scanning:
            TagChip(l.bundleScanning, systemImage: "magnifyingglass", tint: theme.amberInk)
        case .verified(_, _, let totalMb, let withinBudget):
            TagChip(
                String(format: "%.0f MB ✓", totalMb),
                systemImage: "checkmark.seal.fill",
                tint: withinBudget ? theme.personalInk : theme.amberInk
            )
        case .invalid:
            TagChip(l.bundleInvalid, systemImage: "xmark.shield.fill", tint: theme.crimsonInk)
        }
    }
}

// MARK: - 4. Spark Pro Bridge Server

private struct ServerCard: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    @Environment(\.odLang) private var lang
    @State private var draftURL = ""
    @FocusState private var urlFocused: Bool

    private var l: L10n { L10n(lang) }
    private var trimmedDraft: String {
        draftURL.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    var body: some View {
        let condition = vm.health.condition
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                SectionLabel(l.sparkBridgeSectionTitle, systemImage: "sparkles")
                Spacer()
                HStack(spacing: 5) {
                    Circle().fill(theme.color(for: condition)).frame(width: 6, height: 6).accessibilityHidden(true)
                        .frame(width: 12, height: 12)
                    Text(condition == .online ? vm.health.latencyText : (condition == .degraded ? l.statusWarming : l.statusOffline))
                        .font(OpenDeafType.monoSmall)
                        .foregroundStyle(theme.textSecondary)
                }
            }

            HStack(spacing: 8) {
                HStack(spacing: 8) {
                    Image(systemName: "link")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(theme.textTertiary)
                    TextField(l.t("伺服器網址", "服务器网址", "Server URL"), text: $draftURL)
                        .font(OpenDeafType.mono)
                        .foregroundStyle(theme.textPrimary)
                        .keyboardType(.URL)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                        .submitLabel(.go)
                        .focused($urlFocused)
                        .onSubmit(apply)
                }
                .padding(.horizontal, 12)
                .frame(height: 44)
                .background(RoundedRectangle(cornerRadius: 14, style: .continuous).fill(theme.cardRaised))
                .overlay(
                    RoundedRectangle(cornerRadius: 14, style: .continuous)
                        .strokeBorder(urlFocused ? theme.neural.opacity(0.6) : theme.stroke, lineWidth: 0.75)
                )

                Button(action: apply) {
                    Text(l.connect)
                        .font(.system(size: 14, weight: .semibold))
                        .foregroundStyle(theme.inverseText)
                        .padding(.horizontal, 16)
                        .frame(height: 44)
                        .background(RoundedRectangle(cornerRadius: 14, style: .continuous).fill(theme.isLight ? theme.textPrimary : theme.neural))
                }
                .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.95, haptic: .medium))
                .disabled(trimmedDraft.isEmpty)
            }

            HStack(spacing: 8) {
                presetPill(l.t("本機", "本机", "Localhost"), url: "http://127.0.0.1:8731")
                Spacer()
                Button {
                    OpenDeafHaptics.impact(.light)
                    vm.refreshHealth()
                } label: {
                    Image(systemName: "arrow.clockwise")
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(theme.textSecondary)
                        .frame(width: 44, height: 44)
                        .background(Circle().fill(theme.cardRaised))
                }
                .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.9, haptic: nil))
                .accessibilityLabel(l.t("重新檢查 Spark 連線", "重新检查 Spark 连接", "Refresh Spark connection"))
            }
        }
        .onAppear { draftURL = vm.serverURL }
        .onChange(of: vm.serverURL) { _, newValue in
            if !urlFocused { draftURL = newValue }
        }
    }

    private func presetPill(_ title: String, url: String) -> some View {
        let isActive = vm.serverURL.trimmingCharacters(in: CharacterSet(charactersIn: "/")) == url
        return Button {
            OpenDeafHaptics.selection()
            draftURL = url
            vm.offlineBundleManager.offlineModeEnabled = false
            vm.updateServerURL(url)
        } label: {
            Text(title)
                .font(.system(size: 12, weight: .semibold))
                .foregroundStyle(isActive ? theme.neuralInk : theme.textSecondary)
                .padding(.horizontal, 10)
                .frame(height: 30)
                .background(Capsule().fill(isActive ? theme.neural.opacity(0.14) : theme.cardRaised))
                .overlay(Capsule().strokeBorder(isActive ? theme.neural.opacity(0.45) : theme.stroke, lineWidth: 0.75))
        }
        .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.95, haptic: nil))
    }

    private func apply() {
        urlFocused = false
        guard !trimmedDraft.isEmpty else { return }
        OpenDeafHaptics.notification(.success)
        vm.offlineBundleManager.offlineModeEnabled = false
        vm.updateServerURL(trimmedDraft)
    }
}

// MARK: - 5. Sign Language, Display & Digital Signer

struct SignerPicker: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    @Environment(\.odLang) private var lang
    @AppStorage(SignerAvatar.defaultsKey) private var selectedAvatar: SignerAvatar = .sam

    private var l: L10n { L10n(lang) }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            SectionLabel(l.digitalSignerLabel, systemImage: "person.crop.circle")
            PillSegmentedControl(
                items: SignerAvatar.allCases,
                selection: selectedAvatar,
                tint: theme.neural,
                title: { $0.displayName },
                onSelect: { selectedAvatar = $0 }
            )
            .disabled(vm.customVrmURL != nil)
            if vm.customVrmURL != nil {
                Text(l.resetCustomVRMHint)
                    .font(.footnote)
                    .foregroundStyle(theme.textSecondary)
            }
        }
    }
}

private struct PreferencesCard: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    @Environment(\.odLang) private var lang
    @State private var showVrmImporter = false

    private var l: L10n { L10n(lang) }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            VStack(alignment: .leading, spacing: 8) {
                SectionLabel(l.signLanguageLabel, systemImage: "hand.wave")
                PillSegmentedControl(
                    items: SignLanguage.allCases,
                    selection: vm.signLanguage,
                    tint: theme.neural,
                    title: { $0 == .family ? l.t("家庭", "家庭", "Family") : $0.nativeBadge },
                    onSelect: { vm.selectSignLanguage($0) }
                )
            }

            VStack(alignment: .leading, spacing: 8) {
                SectionLabel(l.writtenScriptLabel, systemImage: "character.book.closed")
                PillSegmentedControl(
                    items: WrittenScript.allCases,
                    selection: vm.writtenScript,
                    tint: theme.neural,
                    title: { l.scriptName($0) },
                    onSelect: { vm.selectWrittenScript($0) }
                )
            }

            Rectangle().fill(theme.stroke).frame(height: 0.75)

            Toggle(isOn: Binding(
                get: { vm.highContrastLightMode },
                set: { newValue in
                    OpenDeafHaptics.impact(.medium)
                    withAnimation(.easeInOut(duration: 0.3)) {
                        vm.highContrastLightMode = newValue
                    }
                }
            )) {
                HStack(spacing: 12) {
                    Image(systemName: vm.highContrastLightMode ? "sun.max.fill" : "moon.stars.fill")
                        .font(.system(size: 16, weight: .semibold))
                        .foregroundStyle(vm.highContrastLightMode ? theme.amberInk : theme.neuralInk)
                        .frame(width: 34, height: 34)
                        .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(theme.cardRaised))
                        .contentTransition(.symbolEffect(.replace))
                    VStack(alignment: .leading, spacing: 2) {
                        Text(l.studioLightModeTitle)
                            .font(.system(size: 15, weight: .semibold))
                            .foregroundStyle(theme.textPrimary)
                        Text(l.studioLightModeDesc)
                            .font(.system(size: 12.5))
                            .foregroundStyle(theme.textSecondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
            }
            .tint(theme.isLight ? theme.textPrimary : theme.neural)

            Rectangle().fill(theme.stroke).frame(height: 0.75)

            HStack(spacing: 8) {
                Button {
                    OpenDeafHaptics.impact(.light)
                    showVrmImporter = true
                } label: {
                    Label(vm.customVrmName ?? l.importCustomVRM, systemImage: "figure.stand")
                        .font(.system(size: 13.5, weight: .semibold))
                        .foregroundStyle(theme.textPrimary)
                        .lineLimit(1)
                        .padding(.horizontal, 12)
                        .frame(height: 36)
                        .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(theme.cardRaised))
                        .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous).strokeBorder(theme.stroke, lineWidth: 0.75))
                }
                .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.96, haptic: nil))

                if vm.customVrmURL != nil {
                    Button {
                        OpenDeafHaptics.selection()
                        vm.resetDefaultVrm()
                    } label: {
                        Text(l.reset)
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(theme.amberInk)
                            .padding(.horizontal, 12)
                            .frame(height: 36)
                            .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(theme.amber.opacity(0.12)))
                    }
                    .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.96, haptic: nil))
                }
                Spacer(minLength: 0)
            }
        }
        .settingsCard(cornerRadius: 22, padding: 16)
        .fileImporter(
            isPresented: $showVrmImporter,
            allowedContentTypes: [UTType(filenameExtension: "vrm") ?? .data]
        ) { result in
            if case .success(let url) = result {
                vm.importCustomVrm(from: url)
            }
        }
    }
}

// MARK: - 6. Trust, Human Interpreter Guidance & Safety

private struct TrustAndSafetyCard: View {
    @Environment(\.odTheme) private var theme
    @Environment(\.odLang) private var lang
    @Binding var strictGuardrail: Bool

    private var l: L10n { L10n(lang) }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            SectionLabel(l.interpreterReminderTitle, systemImage: "shield.lefthalf.filled")

            HStack(alignment: .top, spacing: 10) {
                Image(systemName: "person.2.wave.2.fill")
                    .font(.system(size: 15, weight: .semibold))
                    .foregroundStyle(theme.personalInk)
                    .frame(width: 32, height: 32)
                    .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(theme.personal.opacity(0.14)))
                Text(l.interpreterReminderBody)
                    .font(.system(size: 12.5, weight: .regular))
                    .foregroundStyle(theme.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .padding(11)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(RoundedRectangle(cornerRadius: 14, style: .continuous).fill(theme.cardRaised))

            Toggle(isOn: Binding(
                get: { strictGuardrail },
                set: { newValue in
                    OpenDeafHaptics.impact(.medium)
                    strictGuardrail = newValue
                }
            )) {
                HStack(spacing: 12) {
                    Image(systemName: strictGuardrail ? "shield.lefthalf.filled" : "sparkles")
                        .font(.system(size: 16, weight: .semibold))
                        .foregroundStyle(strictGuardrail ? theme.crimsonInk : theme.neuralInk)
                        .frame(width: 34, height: 34)
                        .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(theme.cardRaised))
                        .contentTransition(.symbolEffect(.replace))
                    VStack(alignment: .leading, spacing: 2) {
                        Text(l.strictGuardrailTitle)
                            .font(.system(size: 15, weight: .semibold))
                            .foregroundStyle(theme.textPrimary)
                        Text(strictGuardrail ? l.strictGuardrailOnDesc : l.strictGuardrailOffDesc)
                            .font(.system(size: 12.5))
                            .foregroundStyle(theme.textSecondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
            }
            .tint(theme.isLight ? theme.textPrimary : theme.neural)
        }
        .settingsCard(cornerRadius: 22, padding: 16)
    }
}
