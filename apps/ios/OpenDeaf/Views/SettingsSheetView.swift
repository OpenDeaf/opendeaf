import SwiftUI
import UniformTypeIdentifiers

/// Clean, frontier-AI-lab Settings sheet:
/// Safety guardrail toggle (`@AppStorage("opendeaf_strict_guardrail")`, default OFF),
/// On-Device 0.8B bundle management, Spark Pro bridge connection, language/display preferences,
/// and a quiet Developer Lab entry point.
struct SettingsSheetView: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    @AppStorage(SafetyGuardrail.strictGuardrailDefaultsKey) private var strictGuardrail = false

    var onOpenDeveloperLab: (() -> Void)? = nil

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                SigningAndSafetyCard(strictGuardrail: $strictGuardrail)
                OfflineRuntimeSettingsCard()
                ServerCard()
                PreferencesCard()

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
                                Text("Developer Lab")
                                    .font(.system(size: 15.5, weight: .semibold))
                                    .foregroundStyle(theme.textPrimary)
                                Text("55-Bone Finger Lab · Verification receipts · Bridge metrics")
                                    .font(.system(size: 12.5))
                                    .foregroundStyle(theme.textSecondary)
                            }
                            Spacer()
                            Image(systemName: "chevron.right")
                                .font(.system(size: 12, weight: .semibold))
                                .foregroundStyle(theme.textTertiary)
                        }
                        .glassCard(cornerRadius: 20, padding: 14)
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
        .onAppear {
            strictGuardrail = vm.strictGuardrailEnabled
        }
        .onChange(of: strictGuardrail) { _, newValue in
            if vm.strictGuardrailEnabled != newValue {
                vm.strictGuardrailEnabled = newValue
            }
        }
        .onChange(of: vm.strictGuardrailEnabled) { _, newValue in
            if strictGuardrail != newValue {
                strictGuardrail = newValue
            }
        }
        .task {
            if !vm.offlineBundleManager.offlineModeEnabled {
                vm.refreshHealth()
            }
        }
    }

    private var versionText: String {
        let info = Bundle.main.infoDictionary
        let version = info?["CFBundleShortVersionString"] as? String ?? "1.0"
        let build = info?["CFBundleVersion"] as? String ?? "1"
        return "OpenDeaf for iOS · v\(version) (\(build))"
    }
}

// MARK: - Signing & Safety

private struct SigningAndSafetyCard: View {
    @Environment(\.odTheme) private var theme
    @Binding var strictGuardrail: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            SectionLabel("Signing & Safety", systemImage: "shield.lefthalf.filled")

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
                        Text("Strict Safety Guardrail")
                            .font(.system(size: 15.5, weight: .semibold))
                            .foregroundStyle(theme.textPrimary)
                        Text(strictGuardrail
                             ? "Blocks 3D signing on medical, dosage, financial, or legal phrases (caption only)."
                             : "Off by default — signs any phrase smoothly in 3D with a small written-check note for critical details.")
                            .font(.system(size: 12.5))
                            .foregroundStyle(theme.textSecondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
            }
            .tint(theme.isLight ? theme.textPrimary : theme.neural)
        }
        .glassCard(cornerRadius: 22, padding: 16)
    }
}

// MARK: - On-Device 0.8B Offline Runtime

private struct OfflineRuntimeSettingsCard: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme

    private var manager: OfflineBundleManager { vm.offlineBundleManager }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                SectionLabel("On-Device 0.8B", systemImage: "cpu")
                    .lineLimit(1)
                Spacer()
                bundleStatusChip
            }

            Toggle(isOn: Binding(
                get: { manager.offlineModeEnabled },
                set: { newValue in
                    OpenDeafHaptics.impact(.medium)
                    if newValue {
                        vm.selectOnDeviceEngine()
                    } else {
                        vm.selectSparkProEngine()
                    }
                }
            )) {
                HStack(spacing: 12) {
                    Image(systemName: manager.offlineModeEnabled ? "airplane.circle.fill" : "icloud.fill")
                        .font(.system(size: 16, weight: .semibold))
                        .foregroundStyle(manager.offlineModeEnabled ? theme.personalInk : theme.textSecondary)
                        .frame(width: 34, height: 34)
                        .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(theme.cardRaised))
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Prefer On-Device Offline")
                            .font(.system(size: 15.5, weight: .semibold))
                            .foregroundStyle(theme.textPrimary)
                        Text("Run 100% locally with Apple Neural Engine and zero network requests.")
                            .font(.system(size: 12.5))
                            .foregroundStyle(theme.textSecondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
            }
            .tint(theme.isLight ? theme.textPrimary : theme.personal)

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
                Text("Place an `.opendeaf` bundle in Files → OpenDeaf/Bundles, then tap Scan below.")
                    .font(.system(size: 12.5))
                    .foregroundStyle(theme.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }

            HStack(spacing: 8) {
                Button {
                    OpenDeafHaptics.selection()
                    manager.scanInstalledBundles()
                } label: {
                    Label("Scan Bundles", systemImage: "magnifyingglass")
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(theme.textPrimary)
                        .padding(.horizontal, 12)
                        .frame(height: 36)
                        .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(theme.cardRaised))
                        .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous).strokeBorder(theme.stroke, lineWidth: 0.75))
                }
                .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.96, haptic: nil))

                if let bundle = manager.activeBundle, bundle.isVerified, bundle.hasCoreMLCFM || bundle.hasCoreMLVAE {
                    Button {
                        OpenDeafHaptics.impact(.light)
                        Task { await manager.loadActiveBundleCoreMLModels() }
                    } label: {
                        HStack(spacing: 6) {
                            if manager.isBusy {
                                ProgressView().controlSize(.mini)
                            } else {
                                Image(systemName: "bolt.fill")
                            }
                            Text(manager.coreMLState.isReady ? "Reload ANE" : "Load CoreML")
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
        .glassCard(cornerRadius: 22, padding: 16)
    }

    @ViewBuilder
    private var bundleStatusChip: some View {
        switch manager.verificationState {
        case .notInstalled:
            TagChip("Not Installed", systemImage: "shippingbox", tint: theme.textTertiary)
        case .scanning:
            TagChip("Scanning…", systemImage: "magnifyingglass", tint: theme.amberInk)
        case .verified(_, _, let totalMb, let withinBudget):
            TagChip(
                String(format: "%.0f MB · Ready", totalMb),
                systemImage: "checkmark.seal.fill",
                tint: withinBudget ? theme.personalInk : theme.amberInk
            )
        case .invalid:
            TagChip("Invalid", systemImage: "xmark.shield.fill", tint: theme.crimsonInk)
        }
    }
}

// MARK: - Spark Pro Bridge Server

private struct ServerCard: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    @State private var draftURL = ""
    @FocusState private var urlFocused: Bool

    private var trimmedDraft: String {
        draftURL.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    var body: some View {
        let condition = vm.health.condition
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                SectionLabel("Spark Pro · 35B Bridge", systemImage: "sparkles")
                Spacer()
                HStack(spacing: 5) {
                    PulseStatusDot(color: theme.color(for: condition), isActive: condition == .online, size: 6)
                        .frame(width: 12, height: 12)
                    Text(condition == .online ? vm.health.latencyText : (condition == .degraded ? "Warming" : "Offline"))
                        .font(OpenDeafType.monoSmall)
                        .foregroundStyle(theme.textSecondary)
                }
            }

            HStack(spacing: 8) {
                HStack(spacing: 8) {
                    Image(systemName: "link")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(theme.textTertiary)
                    TextField("http://127.0.0.1:8731", text: $draftURL)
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
                    Text("Connect")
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
                presetPill("Localhost", url: "http://127.0.0.1:8731")
                presetPill("LAN Bridge", url: "http://opendeaf-bridge.local:8731")
                Spacer()
                Button {
                    OpenDeafHaptics.impact(.light)
                    vm.refreshHealth()
                } label: {
                    Image(systemName: "arrow.clockwise")
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(theme.textSecondary)
                        .frame(width: 30, height: 30)
                        .background(Circle().fill(theme.cardRaised))
                }
                .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.9, haptic: nil))
                .accessibilityLabel("Refresh Spark connection")
            }
        }
        .glassCard(cornerRadius: 22, padding: 16)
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

// MARK: - Language, Display & Custom Avatar

private struct PreferencesCard: View {
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    @State private var showVrmImporter = false

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            VStack(alignment: .leading, spacing: 8) {
                SectionLabel("Sign Language", systemImage: "hand.wave")
                PillSegmentedControl(
                    items: SignLanguage.allCases,
                    selection: vm.signLanguage,
                    tint: theme.neural,
                    title: { $0.nativeBadge },
                    onSelect: { vm.selectSignLanguage($0) }
                )
            }

            VStack(alignment: .leading, spacing: 8) {
                SectionLabel("Spoken Voice Input", systemImage: "waveform")
                PillSegmentedControl(
                    items: SpokenLanguage.allCases,
                    selection: vm.spokenLanguage,
                    tint: theme.neural,
                    title: { Self.spokenTitle($0) },
                    onSelect: { vm.selectSpokenLanguage($0) }
                )
            }

            VStack(alignment: .leading, spacing: 8) {
                SectionLabel("Written Script", systemImage: "character.book.closed")
                PillSegmentedControl(
                    items: WrittenScript.allCases,
                    selection: vm.writtenScript,
                    tint: theme.neural,
                    title: { $0.displayName },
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
                        Text("Studio Light Mode")
                            .font(.system(size: 15.5, weight: .semibold))
                            .foregroundStyle(theme.textPrimary)
                        Text("Warm alabaster canvas for bright rooms")
                            .font(.system(size: 12.5))
                            .foregroundStyle(theme.textSecondary)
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
                    Label(vm.customVrmName ?? "Import Custom .vrm Avatar", systemImage: "figure.stand")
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
                        Text("Reset")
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
        .glassCard(cornerRadius: 22, padding: 16)
        .fileImporter(
            isPresented: $showVrmImporter,
            allowedContentTypes: [UTType(filenameExtension: "vrm") ?? .data]
        ) { result in
            if case .success(let url) = result {
                vm.importCustomVrm(from: url)
            }
        }
    }

    private static func spokenTitle(_ language: SpokenLanguage) -> String {
        switch language {
        case .yue: return "廣東話"
        case .zh: return "普通話"
        case .en: return "English"
        }
    }
}
