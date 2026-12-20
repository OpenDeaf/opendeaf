import SwiftUI

/// Private on-device Family Sign Bank: Dad's own recorded signs always win over generated ones.
struct PersonalStudioView: View {
    @Environment(\.odLang) private var uiLanguage
    private var l: L10n { L10n(uiLanguage) }
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme

    @State private var searchText = ""
    @State private var languageFilter: SignLanguage?
    @State private var previewing: PersonalPhrase?
    @State private var pendingDelete: PersonalPhrase?
    @State private var showEnrollment = false
    @Namespace private var filterNamespace

    private var filtered: [PersonalPhrase] {
        let query = searchText.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return vm.phrases
            .filter { languageFilter == nil || $0.signLanguage == languageFilter }
            .filter { phrase in
                guard !query.isEmpty else { return true }
                return [phrase.meaningYue, phrase.meaningZh, phrase.meaningEn, phrase.glossHint]
                    .contains { $0.lowercased().contains(query) }
            }
            .sorted { $0.createdAt > $1.createdAt }
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                header
                searchBar
                filterBar
                if filtered.isEmpty {
                    emptyState
                } else {
                    LazyVGrid(columns: [GridItem(.adaptive(minimum: 160, maximum: 280), spacing: 12)], spacing: 12) {
                        ForEach(filtered) { phrase in
                            Button {
                                previewing = phrase
                            } label: {
                                PhraseCard(phrase: phrase, script: vm.writtenScript)
                            }
                            .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.96, haptic: .light))
                            .contextMenu {
                                Button {
                                    previewing = phrase
                                } label: {
                                    Label(l.t("預覽", "预览", "Preview"), systemImage: "play.circle")
                                }
                                Button(role: .destructive) {
                                    pendingDelete = phrase
                                } label: {
                                    Label(l.t("刪除", "删除", "Delete"), systemImage: "trash")
                                }
                            }
                            .transition(.scale(scale: 0.9).combined(with: .opacity))
                        }
                    }
                    .animation(.spring(response: 0.4, dampingFraction: 0.85), value: filtered.map(\.id))
                }
            }
            .padding(.horizontal, OpenDeafLayout.gutter)
            .padding(.top, 12)
            .padding(.bottom, OpenDeafLayout.tabBarClearance + 64)
            .frame(maxWidth: OpenDeafLayout.contentMaxWidth)
            .frame(maxWidth: .infinity)
        }
        .scrollDismissesKeyboard(.interactively)
        .overlay(alignment: .bottomTrailing) {
            Button {
                OpenDeafHaptics.impact(.medium)
                showEnrollment = true
            } label: {
                HStack(spacing: 8) {
                    Image(systemName: "plus").font(.system(size: 16, weight: .bold))
                    Text(l.t("錄製家庭手語", "录制家庭手语", "Record Personal Sign")).font(.system(size: 15, weight: .semibold))
                }
                .foregroundStyle(theme.inverseText)
                .padding(.horizontal, 20)
                .frame(height: 52)
                .background(Capsule().fill(theme.isLight ? theme.personalInk : theme.personal))
                .shadow(color: theme.personal.opacity(theme.isLight ? 0.25 : 0.45), radius: 16, y: 6)
            }
            .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.94, haptic: nil))
            .padding(.trailing, 20)
            .padding(.bottom, OpenDeafLayout.tabBarClearance - 16)
            .accessibilityHint(l.t("開啟家庭手語錄製", "打开家庭手语录制", "Opens personal sign enrollment"))
        }
        .sheet(item: $previewing) { phrase in
            PhrasePreviewSheet(phrase: phrase)
                .presentationDetents([.medium, .large])
                .presentationDragIndicator(.visible)
                .presentationCornerRadius(32)
                .odPresentationChrome(theme)
        }
        .sheet(isPresented: $showEnrollment) {
            EnrollmentSheet()
                .presentationDetents([.large])
                .presentationDragIndicator(.visible)
                .presentationCornerRadius(32)
                .odPresentationChrome(theme)
        }
        .confirmationDialog(
            l.t("刪除此家庭手語？", "删除此家庭手语？", "Delete this personal sign?"),
            isPresented: Binding(get: { pendingDelete != nil }, set: { if !$0 { pendingDelete = nil } }),
            titleVisibility: .visible,
            presenting: pendingDelete
        ) { phrase in
            Button(l.t("刪除", "删除", "Delete") + " “\(phrase.label(for: vm.writtenScript))”", role: .destructive) {
                OpenDeafHaptics.notification(.warning)
                withAnimation(.spring(response: 0.4, dampingFraction: 0.85)) {
                    vm.deletePhrase(phrase)
                }
                pendingDelete = nil
            }
            Button(l.cancel, role: .cancel) { pendingDelete = nil }
        } message: { _ in
            Text(l.t("此錄製將從 iPhone 永久刪除。", "此录制将从 iPhone 永久删除。", "The recording is removed from this iPhone. This can't be undone."))
        }
    }

    // MARK: Sections

    private var header: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .lastTextBaseline) {
                VStack(alignment: .leading, spacing: 2) {
                    SectionLabel(l.t("工作室", "工作室", "Studio"), systemImage: "square.grid.2x2.fill")
                    Text(l.t("家庭手語庫", "家庭手语库", "Family Sign Bank"))
                        .font(.system(size: 30, weight: .bold))
                        .foregroundStyle(theme.textPrimary)
                }
                Spacer()
                Text("\(vm.phrases.count)")
                    .font(.system(size: 30, weight: .bold, design: .monospaced))
                    .foregroundStyle(theme.personalInk)
                    .contentTransition(.numericText())
                    .accessibilityLabel(l.savedPhrasesSubtitle(count: vm.phrases.count))
            }

            HStack(spacing: 8) {
                Image(systemName: "lock.shield.fill")
                    .font(.system(size: 12, weight: .bold))
                Text(l.t("私密儲存於此 iPhone", "私密保存在此 iPhone", "100% Private · Stored locally on this iPhone"))
                    .font(.system(size: 13, weight: .semibold))
            }
            .foregroundStyle(theme.personalInk)
            .padding(.horizontal, 12)
            .padding(.vertical, 7)
            .background(Capsule().fill(theme.personal.opacity(theme.isLight ? 0.1 : 0.12)))
            .overlay(Capsule().strokeBorder(theme.personal.opacity(0.35), lineWidth: 1))
        }
    }

    private var searchBar: some View {
        HStack(spacing: 10) {
            Image(systemName: "magnifyingglass")
                .foregroundStyle(theme.textTertiary)
            TextField(l.t("搜尋粵語、普通話、英語或詞彙", "搜索粤语、普通话、英语或词汇", "Search 粵 · 普 · English · gloss"), text: $searchText)
                .font(.system(size: 16))
                .foregroundStyle(theme.textPrimary)
                .autocorrectionDisabled()
                .submitLabel(.search)
            if !searchText.isEmpty {
                Button {
                    searchText = ""
                } label: {
                    Image(systemName: "xmark.circle.fill").foregroundStyle(theme.textTertiary)
                }
                .buttonStyle(.plain)
                .accessibilityLabel(l.t("清除搜尋", "清除搜索", "Clear search"))
            }
        }
        .padding(.horizontal, 14)
        .frame(height: 46)
        .background(RoundedRectangle(cornerRadius: 16, style: .continuous).fill(theme.card))
        .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).strokeBorder(theme.stroke, lineWidth: 1))
    }

    private var filterBar: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 6) {
                SelectablePill(title: l.t("全部", "全部", "All"), isSelected: languageFilter == nil, tint: theme.personal,
                               namespace: filterNamespace, groupID: "studioFilter") {
                    select(nil)
                }
                ForEach(SignLanguage.allCases) { language in
                    SelectablePill(title: l.signBadge(language), isSelected: languageFilter == language, tint: theme.personal,
                                   namespace: filterNamespace, groupID: "studioFilter") {
                        select(language)
                    }
                }
            }
            .padding(3)
            .background(Capsule().fill(theme.isLight ? theme.canvasDeep : theme.canvasDeep.opacity(0.8)))
            .overlay(Capsule().strokeBorder(theme.stroke, lineWidth: 1))
        }
        .scrollClipDisabled()
    }

    private func select(_ language: SignLanguage?) {
        guard languageFilter != language else { return }
        OpenDeafHaptics.selection()
        withAnimation(.spring(response: 0.36, dampingFraction: 0.78)) { languageFilter = language }
    }

    private var emptyState: some View {
        VStack(spacing: 14) {
            ZStack {
                Circle().fill(theme.personal.opacity(0.12)).frame(width: 84, height: 84)
                Image(systemName: vm.phrases.isEmpty ? "hand.raised.fingers.spread" : "magnifyingglass")
                    .font(.system(size: 32, weight: .light))
                    .foregroundStyle(theme.personalInk)
            }
            Text(vm.phrases.isEmpty ? l.t("儲存家人的手語", "保存家人的手语", "Save your family’s signs") : l.t("找不到手語", "找不到手语", "No matching signs"))
                .font(.system(size: 20, weight: .semibold))
                .foregroundStyle(theme.textPrimary)
            Text(vm.phrases.isEmpty
                 ? l.t("錄製家人常用的手語，播放時會優先使用。", "录制家人常用的手语，播放时会优先使用。", "Record your family’s signs. Matching recordings play first.")
                 : l.t("請試用其他字詞或語言。", "请尝试其他字词或语言。", "Try another word or language filter."))
                .font(.system(size: 15))
                .foregroundStyle(theme.textSecondary)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 380)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 48)
    }
}

// MARK: - Phrase Card

private struct PhraseCard: View {
    @Environment(\.odLang) private var uiLanguage
    private var l: L10n { L10n(uiLanguage) }
    var phrase: PersonalPhrase
    var script: WrittenScript
    @Environment(\.odTheme) private var theme

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 6) {
                TagChip(l.signBadge(phrase.signLanguage), tint: theme.personalInk)
                Spacer(minLength: 0)
                if phrase.isHighStakes {
                    Image(systemName: "shield.lefthalf.filled")
                        .font(.system(size: 12, weight: .bold))
                        .foregroundStyle(theme.crimsonInk)
                        .accessibilityLabel(l.t("重要內容", "重要内容", "High-stakes phrase"))
                }
            }

            Text(phrase.label(for: script))
                .font(.system(size: 20, weight: .bold))
                .foregroundStyle(theme.textPrimary)
                .lineLimit(2)
                .multilineTextAlignment(.leading)
                .frame(maxWidth: .infinity, alignment: .leading)

            VStack(alignment: .leading, spacing: 3) {
                labelRow("粵", phrase.meaningYue)
                labelRow("普", phrase.meaningZh)
                labelRow("EN", phrase.meaningEn)
            }

            Spacer(minLength: 0)

            HStack(spacing: 6) {
                Image(systemName: "film.stack")
                    .font(.system(size: 10, weight: .semibold))
                Text(clipSummary)
                    .font(OpenDeafType.monoSmall)
                    .lineLimit(1)
                Spacer(minLength: 0)
                Image(systemName: "play.circle.fill")
                    .font(.system(size: 22))
                    .foregroundStyle(theme.personal)
            }
            .foregroundStyle(theme.textTertiary)
        }
        .frame(maxWidth: .infinity, minHeight: 176, alignment: .topLeading)
        .glassCard(cornerRadius: 22, padding: 14)
        .accessibilityElement(children: .combine)
        .accessibilityHint(l.t("開啟預覽", "打开预览", "Opens preview"))
    }

    @ViewBuilder
    private func labelRow(_ prefix: String, _ value: String) -> some View {
        if !value.isEmpty {
            HStack(alignment: .firstTextBaseline, spacing: 6) {
                Text(prefix)
                    .font(.system(size: 9, weight: .bold, design: .monospaced))
                    .foregroundStyle(theme.textTertiary)
                    .frame(width: 16, alignment: .leading)
                Text(value)
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(theme.textSecondary)
                    .lineLimit(1)
            }
        }
    }

    private var clipSummary: String {
        let count = phrase.clips.count
        let duration = phrase.clips.first?.durationSeconds ?? 0
        return count > 1 ? String(format: "%.1fs ×%d", duration, count) : String(format: "%.1fs", duration)
    }
}

// MARK: - Preview Sheet

private struct PhrasePreviewSheet: View {
    @Environment(\.odLang) private var uiLanguage
    private var l: L10n { L10n(uiLanguage) }
    var phrase: PersonalPhrase
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    @Environment(\.dismiss) private var dismiss
    @State private var isPlaying = true
    @State private var progress: Double = 0
    @State private var speed: PlaybackSpeed = .normal

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                HStack(alignment: .top) {
                    VStack(alignment: .leading, spacing: 4) {
                        TierBadgePill(tier: .personalClip, compact: true)
                        Text(phrase.label(for: vm.writtenScript))
                            .font(.system(size: 28, weight: .bold))
                            .foregroundStyle(theme.textPrimary)
                    }
                    Spacer()
                    GlassIconButton(systemName: "xmark", size: 38, accessibilityLabel: l.close) { dismiss() }
                }

                ZStack {
                    RoundedRectangle(cornerRadius: 26, style: .continuous).fill(theme.card)
                    AmbientGlow(color: theme.personal, intensity: 0.8)
                    VRMAvatarStageView(
                        clip: phrase.clips.first,
                        isPlaying: $isPlaying,
                        speed: speed,
                        progress: $progress,
                        isLightSurface: theme.isLight,
                        customVrmURL: vm.customVrmURL
                    )
                }
                .frame(height: 300)
                .clipShape(RoundedRectangle(cornerRadius: 26, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: 26, style: .continuous).strokeBorder(theme.personal.opacity(0.3), lineWidth: 1))

                HStack(spacing: 10) {
                    GlassIconButton(
                        systemName: isPlaying ? "pause.fill" : "play.fill",
                        size: 46,
                        tint: theme.personal,
                        filled: true,
                        accessibilityLabel: isPlaying ? l.pauseA11y : l.playA11y
                    ) {
                        isPlaying.toggle()
                    }
                    GlassIconButton(systemName: "gobackward", size: 40, accessibilityLabel: l.replayButton) {
                        progress = 0
                        isPlaying = true
                    }
                    TimelineScrubber(progress: $progress, tint: theme.personal)
                }

                PillSegmentedControl(
                    items: PlaybackSpeed.allCases,
                    selection: speed,
                    tint: theme.personal,
                    title: { $0.label },
                    onSelect: { speed = $0 }
                )

                VStack(alignment: .leading, spacing: 10) {
                    meaningRow(l.spokenLanguageShort(.yue), phrase.meaningYue)
                    meaningRow(l.spokenLanguageShort(.zh), phrase.meaningZh)
                    meaningRow("English", phrase.meaningEn)
                    if !phrase.glossHint.isEmpty {
                        meaningRow(l.t("詞彙", "词汇", "Gloss"), phrase.glossHint, mono: true)
                    }
                }
                .glassCard(cornerRadius: 20, padding: 14)

                ReviewActionButton(title: l.t("在舞台播放", "在舞台播放", "Play on Sign stage"), systemImage: "hand.wave.fill", style: .primary(theme.personal)) {
                    OpenDeafHaptics.impact(.medium)
                    vm.previewPhrase(phrase)
                    dismiss()
                    withAnimation(.spring(response: 0.45, dampingFraction: 0.85)) {
                        vm.selectedTab = .signStage
                    }
                }
            }
            .padding(22)
            .frame(maxWidth: 640)
            .frame(maxWidth: .infinity)
        }
        .background(theme.canvas.ignoresSafeArea())
    }

    @ViewBuilder
    private func meaningRow(_ title: String, _ value: String, mono: Bool = false) -> some View {
        HStack(alignment: .firstTextBaseline) {
            Text(title.uppercased())
                .font(OpenDeafType.label)
                .foregroundStyle(theme.textTertiary)
                .frame(width: 78, alignment: .leading)
            Text(value.isEmpty ? "—" : value)
                .font(mono ? OpenDeafType.mono : .system(size: 16, weight: .medium))
                .foregroundStyle(value.isEmpty ? theme.textTertiary : theme.textPrimary)
            Spacer(minLength: 0)
        }
    }
}

// MARK: - Enrollment Sheet

/// Capture (live or demo) → label in 粵 / 普 / English → save on-device.
private struct EnrollmentSheet: View {
    @Environment(\.odLang) private var uiLanguage
    private var l: L10n { L10n(uiLanguage) }
    @EnvironmentObject private var vm: AppViewModel
    @Environment(\.odTheme) private var theme
    @Environment(\.dismiss) private var dismiss

    @State private var capturedClip: CanonicalClip?
    @State private var meaningYue = ""
    @State private var meaningZh = ""
    @State private var meaningEn = ""
    @State private var glossHint = ""
    @State private var language: SignLanguage = .family
    @State private var previewPlaying = true
    @State private var previewProgress: Double = 0
    @FocusState private var focusedField: Field?

    private enum Field: Hashable { case yue, zh, en, gloss }

    private var canSave: Bool {
        capturedClip != nil && !(meaningYue + meaningZh + meaningEn).trimmingCharacters(in: .whitespaces).isEmpty
    }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    stepHeader(number: 1, title: l.t("錄製手語", "录制手语", "Capture the sign"), done: capturedClip != nil)
                    captureArea
                    captureControls

                    stepHeader(number: 2, title: l.t("填寫意思", "填写意思", "Label it"), done: canSave)
                    labelsCard

                    stepHeader(number: 3, title: l.signLanguageLabel, done: true)
                    PillSegmentedControl(
                        items: SignLanguage.allCases,
                        selection: language,
                        tint: theme.personal,
                        title: { l.signBadge($0) },
                        onSelect: { language = $0 }
                    )

                    HStack(spacing: 8) {
                        Image(systemName: "lock.fill").font(.system(size: 11, weight: .bold))
                        Text(l.t("只儲存於此 iPhone。", "仅保存在此 iPhone。", "Saved only on this iPhone. Never uploaded."))
                            .font(.system(size: 13, weight: .medium))
                    }
                    .foregroundStyle(theme.personalInk)
                    .padding(.top, 4)
                }
                .padding(.horizontal, 22)
                .padding(.top, 8)
                .padding(.bottom, 32)
                .frame(maxWidth: 640)
                .frame(maxWidth: .infinity)
            }
            .scrollDismissesKeyboard(.interactively)
            .background(theme.canvas.ignoresSafeArea())
            .navigationTitle(l.t("錄製家庭手語", "录制家庭手语", "Record Personal Sign"))
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button(l.cancel) {
                        if vm.isRecordingSign { vm.stopSignCapture() }
                        dismiss()
                    }
                    .foregroundStyle(theme.textSecondary)
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button(l.t("儲存", "保存", "Save")) { save() }
                        .fontWeight(.semibold)
                        .foregroundStyle(canSave ? theme.personalInk : theme.textTertiary)
                        .disabled(!canSave)
                }
            }
        }
        .onAppear { language = vm.signLanguage }
        .onChange(of: vm.pendingSltReview) { _, review in
            guard let review else { return }
            adopt(review.capturedClip, suggestedText: review.text)
            vm.dismissPendingSlt()
        }
    }

    // MARK: Capture

    private var captureArea: some View {
        ZStack {
            if let clip = capturedClip {
                RoundedRectangle(cornerRadius: 24, style: .continuous).fill(theme.card)
                AmbientGlow(color: theme.personal, intensity: 0.7)
                VRMAvatarStageView(
                    clip: clip,
                    isPlaying: $previewPlaying,
                    speed: .normal,
                    progress: $previewProgress,
                    isLightSurface: theme.isLight,
                    customVrmURL: vm.customVrmURL
                )
                VStack {
                    HStack {
                        TagChip(l.t("已錄製", "已录制", "Captured") + " · \(clip.frames.count) " + l.t("格", "帧", "frames"), systemImage: "checkmark", tint: theme.personalInk)
                        Spacer()
                    }
                    Spacer()
                }
                .padding(12)
                .transition(.opacity)
            } else {
                let session = vm.previewSession
                if session != nil {
                    CameraPreviewView(session: session)
                } else {
                    StudioGridBackground(accent: theme.personal)
                }
                LivePoseOverlayCanvas(overlay: vm.liveOverlay)
                if vm.isRecordingSign {
                    VStack {
                        HStack {
                            HStack(spacing: 4) {
                                PulseStatusDot(color: theme.amber, size: 6).frame(width: 14, height: 14)
                                Text(l.t("錄製中", "录制中", "Recording") + " · F\(vm.liveOverlay.frameCount)")
                                    .font(OpenDeafType.monoSmall)
                                    .foregroundStyle(Color.white)
                            }
                            .padding(.horizontal, 8)
                            .padding(.vertical, 4)
                            .background(Capsule().fill(Color.black.opacity(0.5)))
                            Spacer()
                        }
                        Spacer()
                    }
                    .padding(12)
                }
            }
        }
        .frame(height: 260)
        .clipShape(RoundedRectangle(cornerRadius: 24, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 24, style: .continuous)
                .strokeBorder(capturedClip != nil ? theme.personal.opacity(0.5) : theme.stroke, lineWidth: 1)
        )
        .animation(.easeInOut(duration: 0.3), value: capturedClip?.id)
    }

    @ViewBuilder
    private var captureControls: some View {
        if capturedClip != nil {
            ReviewActionButton(title: l.t("重新錄製", "重新录制", "Re-capture"), systemImage: "arrow.counterclockwise", style: .tertiary) {
                capturedClip = nil
            }
        } else {
            VStack(spacing: 10) {
                HStack(spacing: 10) {
                    ReviewActionButton(
                        title: vm.isRecordingSign ? l.t("停止", "停止", "Stop") : l.t("開始錄製", "开始录制", "Record live"),
                        systemImage: vm.isRecordingSign ? "stop.fill" : "record.circle",
                        style: .primary(vm.isRecordingSign ? theme.amber : theme.personal)
                    ) {
                        if vm.isRecordingSign {
                            OpenDeafHaptics.notification(.success)
                            vm.stopSignCapture()
                        } else {
                            OpenDeafHaptics.impact(.heavy)
                            vm.startSignCapture()
                        }
                    }
                    ReviewActionButton(title: l.t("示範片段", "演示片段", "Demo clip"), systemImage: "wand.and.stars", style: .secondary(theme.personal)) {
                        OpenDeafHaptics.impact(.medium)
                        vm.runDemoSignCapture()
                    }
                    .disabled(vm.isRecordingSign)
                }

                if let stageClip = vm.activeClip, !vm.isRecordingSign {
                    Button {
                        adopt(stageClip, suggestedText: nil)
                    } label: {
                        Label(l.t("使用舞台上的手語片段", "使用舞台上的手语片段", "Use the clip currently on the Sign stage"), systemImage: "hand.wave")
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(theme.textSecondary)
                    }
                    .buttonStyle(.plain)
                    .padding(.top, 2)
                }
            }
            .animation(.spring(response: 0.35, dampingFraction: 0.85), value: vm.isRecordingSign)
        }
    }

    // MARK: Labels

    private var labelsCard: some View {
        VStack(spacing: 0) {
            labelField(l.spokenLanguageShort(.yue), placeholder: l.t("例如：屋企食飯", "例如：屋企食饭", "e.g. 屋企食飯"), text: $meaningYue, field: .yue)
            divider
            labelField(l.spokenLanguageShort(.zh), placeholder: l.t("例如：在家吃飯", "例如：在家吃饭", "e.g. 在家吃饭"), text: $meaningZh, field: .zh)
            divider
            labelField("English", placeholder: l.t("例如：dinner at home", "例如：dinner at home", "e.g. dinner at home"), text: $meaningEn, field: .en)
            divider
            labelField(l.t("詞彙", "词汇", "Gloss"), placeholder: l.t("選填 · HOME EAT", "选填 · HOME EAT", "optional · HOME EAT"), text: $glossHint, field: .gloss, mono: true)
        }
        .glassCard(cornerRadius: 20, padding: 4)
    }

    private var divider: some View {
        Rectangle().fill(theme.stroke).frame(height: 1).padding(.leading, 96)
    }

    private func labelField(_ title: String, placeholder: String, text: Binding<String>, field: Field, mono: Bool = false) -> some View {
        HStack(spacing: 12) {
            Text(title)
                .font(.system(size: 13, weight: .semibold))
                .foregroundStyle(focusedField == field ? theme.personalInk : theme.textTertiary)
                .frame(width: 72, alignment: .leading)
            TextField(placeholder, text: text)
                .font(mono ? OpenDeafType.mono : .system(size: 17, weight: .medium))
                .foregroundStyle(theme.textPrimary)
                .focused($focusedField, equals: field)
                .submitLabel(field == .gloss ? .done : .next)
                .textInputAutocapitalization(mono ? .characters : .sentences)
                .onSubmit { advance(from: field) }
        }
        .padding(.horizontal, 12)
        .frame(height: 52)
    }

    private func advance(from field: Field) {
        switch field {
        case .yue: focusedField = .zh
        case .zh: focusedField = .en
        case .en: focusedField = .gloss
        case .gloss: focusedField = nil
        }
    }

    private func stepHeader(number: Int, title: String, done: Bool) -> some View {
        HStack(spacing: 10) {
            ZStack {
                Circle()
                    .fill(done ? theme.personal : theme.cardRaised)
                    .frame(width: 24, height: 24)
                if done {
                    Image(systemName: "checkmark")
                        .font(.system(size: 11, weight: .bold))
                        .foregroundStyle(theme.inverseText)
                } else {
                    Text("\(number)")
                        .font(.system(size: 12, weight: .bold, design: .monospaced))
                        .foregroundStyle(theme.textSecondary)
                }
            }
            Text(title)
                .font(.system(size: 17, weight: .semibold))
                .foregroundStyle(theme.textPrimary)
        }
        .animation(.spring(response: 0.35, dampingFraction: 0.75), value: done)
    }

    // MARK: Actions

    private func adopt(_ clip: CanonicalClip, suggestedText: String?) {
        OpenDeafHaptics.notification(.success)
        withAnimation(.spring(response: 0.4, dampingFraction: 0.85)) {
            capturedClip = clip
            previewProgress = 0
            previewPlaying = true
        }
        if let text = suggestedText?.trimmingCharacters(in: .whitespacesAndNewlines), !text.isEmpty {
            switch vm.writtenScript {
            case .zhHantHK: if meaningYue.isEmpty { meaningYue = text }
            case .zhHans: if meaningZh.isEmpty { meaningZh = text }
            case .en: if meaningEn.isEmpty { meaningEn = text }
            }
        }
    }

    private func save() {
        guard let clip = capturedClip else { return }
        vm.enrollPersonalPhrase(
            meaningYue: meaningYue.trimmingCharacters(in: .whitespacesAndNewlines),
            meaningZh: meaningZh.trimmingCharacters(in: .whitespacesAndNewlines),
            meaningEn: meaningEn.trimmingCharacters(in: .whitespacesAndNewlines),
            glossHint: glossHint.trimmingCharacters(in: .whitespacesAndNewlines),
            signLanguage: language,
            clip: clip
        )
        OpenDeafHaptics.notification(.success)
        dismiss()
    }
}
