import AVFoundation
import PhotosUI
import SwiftUI
import UniformTypeIdentifiers

/// Phase 3B iOS Universal Document / PDF Translator Sheet (`/api/v3/doc/upload` & `/api/v3/doc/translate`).
///
/// Lets the user pick a PDF, DOCX, TXT, MD, or HTML file via `.fileImporter` OR paste a government,
/// hospital, legal, or news notice, inspect every verified `ClausePlanV2` with `status6`, exact zero-float
/// HKSL quantity obligations, NMM cues, high-stakes safety banner, and PCPD PII redaction notice,
/// and tap "用 3D 手語播放" to play any verified clause straight on the 3D VRM stage.
struct DocumentTranslatorSheet: View {
  @EnvironmentObject private var vm: AppViewModel
  @Environment(\.odTheme) private var theme
  @Environment(\.odLang) private var lang
  @Environment(\.dismiss) private var dismiss

  private var l: L10n { L10n(lang) }

  private enum InputMode: String, CaseIterable, Hashable {
    case paste
    case upload

    func title(_ l: L10n) -> String {
      switch self {
      case .paste: return l.docTabPaste
      case .upload: return l.docTabUpload
      }
    }
  }

  @State private var inputMode: InputMode = .paste
  @State private var pastedText: String = ""
  @State private var domain: DocDomain = .civic
  @State private var civicStrict: Bool = true

  @State private var showFileImporter = false
  @State private var selectedFileURL: URL?
  @State private var selectedFileName: String?
  @State private var selectedFileBytes: Int?

  @State private var docHealth: DocHealthResponse?
  @State private var isTranslating = false
  @State private var result: DocTranslateResponse?
  @State private var translationError: Error?
  @State private var translateTask: Task<Void, Never>?

  private static let allowedDocumentTypes: [UTType] = {
    var types: [UTType] = [.pdf, .plainText, .html, .utf8PlainText]
    if let docx = UTType(filenameExtension: "docx") { types.append(docx) }
    if let md = UTType(filenameExtension: "md") { types.append(md) }
    if let markdown = UTType(filenameExtension: "markdown") { types.append(markdown) }
    return types
  }()

  private var sampleNotices: [(title: String, domain: DocDomain, strict: Bool, text: String)] { [
    (
      l.t("津貼通告", "津贴通知", "Allowance notice"),
      .civic,
      true,
      l.t("每名合資格長者可獲 HK$12,500 津貼。申請尚未截止，毋須親身排隊。", "每名合资格长者可获 HK$12,500 津贴。申请尚未截止，无需亲自排队。", "Eligible seniors can receive HK$12,500. Applications are still open. No in-person queue is required.")
    ),
    (
      l.t("醫院轉介", "医院转诊", "Hospital referral"),
      .medical,
      true,
      l.t("專科覆診時間為 5 月 15 日上午 9:30。請攜帶轉介信。", "专科复诊时间为 5 月 15 日上午 9:30。请携带转诊信。", "Your appointment is on May 15 at 9:30 am. Bring your referral letter.")
    ),
    (
      l.t("本地新聞", "本地新闻", "Local news"),
      .news,
      false,
      l.t("今日天氣晴朗，港鐵維持正常班次。", "今天天气晴朗，港铁维持正常班次。", "Sunny skies today. Trains are running on schedule.")
    ),
  ] }

  var body: some View {
    NavigationStack {
      ScrollView {
        VStack(alignment: .leading, spacing: 16) {
          HStack(spacing: 10) {
            ScanPhotoButton { result, allowSpark in
              vm.submitScan(result, allowSpark: allowSpark)
              dismiss()
            }
            VStack(alignment: .leading, spacing: 2) {
              Text(l.scanTextTitle)
                .font(.system(size: 14, weight: .semibold))
                .foregroundStyle(theme.textPrimary)
              Text(l.scanAndSignSubtitle)
                .font(.system(size: 12))
                .foregroundStyle(theme.textSecondary)
                .lineLimit(2)
            }
            Spacer(minLength: 0)
          }
          .glassCard(cornerRadius: 18, padding: 12)
          .disabled(isTranslating)
          headerStatusCard

          if vm.offlineBundleManager.offlineModeEnabled {
            offlineModeNoticeCard
          }

          inputCard.disabled(isTranslating)

          if let translationError {
            errorBanner(l.documentError(translationError))
          }

          if let result {
            resultsSection(result)
          }
        }
        .padding(.horizontal, OpenDeafLayout.gutter)
        .padding(.top, 10)
        .padding(.bottom, 32)
        .frame(maxWidth: OpenDeafLayout.contentMaxWidth)
        .frame(maxWidth: .infinity)
      }
      .background(theme.canvas.ignoresSafeArea())
      .scrollDismissesKeyboard(.interactively)
      .navigationTitle(l.docNavTitle)
      .navigationBarTitleDisplayMode(.inline)
      .toolbar {
        ToolbarItem(placement: .topBarTrailing) {
          Button(l.done) {
            translateTask?.cancel()
            dismiss()
          }
          .font(.system(size: 16, weight: .semibold))
          .foregroundStyle(theme.neuralInk)
        }
      }
    }
    .onChange(of: pastedText) { _, _ in result = nil }
    .onChange(of: inputMode) { _, _ in result = nil }
    .onChange(of: domain) { _, _ in result = nil }
    .onChange(of: civicStrict) { _, _ in result = nil }
    .fileImporter(
      isPresented: $showFileImporter,
      allowedContentTypes: Self.allowedDocumentTypes,
      allowsMultipleSelection: false
    ) { selection in
      handleFileImport(selection)
    }
    .task {
      guard !vm.offlineBundleManager.offlineModeEnabled else { return }
      docHealth = try? await vm.docTranslateClient.docHealth(serverURL: vm.serverURL)
    }
    .onDisappear {
      translateTask?.cancel()
    }
  }

  // MARK: - Header Status

  private var headerStatusCard: some View {
    VStack(alignment: .leading, spacing: 8) {
      HStack(spacing: 10) {
        Image(systemName: "doc.text.viewfinder")
          .font(.system(size: 20, weight: .bold))
          .foregroundStyle(theme.neuralInk)
          .frame(width: 40, height: 40)
          .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(theme.neural.opacity(0.14)))
        VStack(alignment: .leading, spacing: 2) {
          Text(l.docHeaderTitle)
            .font(.system(size: 15, weight: .bold))
            .foregroundStyle(theme.textPrimary)
          Text(l.docHeaderSubtitle)
            .font(.system(size: 12, weight: .medium))
            .foregroundStyle(theme.textSecondary)
            .fixedSize(horizontal: false, vertical: true)
        }
      }
      if let health = docHealth {
        HStack(spacing: 6) {
          TagChip(health.isHealthy ? l.statusConnected : l.statusOffline, systemImage: "lock.shield", tint: theme.neuralInk)
          TagChip(health.supportedFormats.map { $0.uppercased() }.joined(separator: " · "), tint: theme.textSecondary)
        }
      }
    }
    .glassCard(cornerRadius: 22, padding: 14)
  }

  private var offlineModeNoticeCard: some View {
    HStack(alignment: .top, spacing: 10) {
      Image(systemName: "airplane.circle.fill")
        .font(.system(size: 18, weight: .bold))
        .foregroundStyle(theme.amberInk)
      VStack(alignment: .leading, spacing: 3) {
        Text(l.docOfflineTitle)
          .font(.system(size: 13, weight: .bold))
          .foregroundStyle(theme.amberInk)
        Text(
          vm.offlineBundleManager.canSynthesizeOffline
            ? l.docOfflineWithBundle
            : l.docOfflineNoBundle
        )
          .font(.system(size: 12, weight: .medium))
          .foregroundStyle(theme.textSecondary)
          .fixedSize(horizontal: false, vertical: true)
      }
    }
    .padding(12)
    .frame(maxWidth: .infinity, alignment: .leading)
    .background(RoundedRectangle(cornerRadius: 16, style: .continuous).fill(theme.amber.opacity(0.12)))
    .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).strokeBorder(theme.amber.opacity(0.4), lineWidth: 1))
  }

  // MARK: - Input Card

  private var inputCard: some View {
    VStack(alignment: .leading, spacing: 14) {
      PillSegmentedControl(
        items: InputMode.allCases,
        selection: inputMode,
        tint: theme.neural,
        title: { $0.title(l) },
        onSelect: { inputMode = $0 }
      )

      if inputMode == .paste {
        VStack(alignment: .leading, spacing: 8) {
          HStack {
            SectionLabel(l.docSourceTextLabel, systemImage: "text.alignleft")
            Spacer()
            if !pastedText.isEmpty {
              Button(l.clear) {
                pastedText = ""
                result = nil
                translationError = nil
              }
              .font(OpenDeafType.monoSmall)
              .foregroundStyle(theme.textTertiary)
            }
          }

          ZStack(alignment: .topLeading) {
            TextEditor(text: $pastedText)
              .font(.system(size: 15, weight: .regular))
              .foregroundStyle(theme.textPrimary)
              .scrollContentBackground(.hidden)
              .frame(minHeight: 132, maxHeight: 220)
              .padding(8)
            if pastedText.isEmpty {
              Text(l.docPastePlaceholder)
                .font(.system(size: 14))
                .foregroundStyle(theme.textTertiary)
                .padding(.horizontal, 13)
                .padding(.vertical, 16)
                .allowsHitTesting(false)
            }
          }
          .background(RoundedRectangle(cornerRadius: 14, style: .continuous).fill(theme.isLight ? theme.canvas : theme.canvasDeep.opacity(0.85)))
          .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous).strokeBorder(theme.stroke, lineWidth: 1))

          Menu {
            ForEach(sampleNotices, id: \.title) { sample in
              Button(sample.title) {
                OpenDeafHaptics.selection()
                pastedText = sample.text
                domain = sample.domain
                civicStrict = sample.strict
                translationError = nil
              }
            }
          } label: {
            Label(l.t("試用範例文字", "试用示例文本", "Try a sample document"), systemImage: "doc.badge.plus")
              .font(.subheadline.weight(.semibold))
              .foregroundStyle(theme.neuralInk)
              .frame(minHeight: 36)
          }
        }
      } else {
        VStack(alignment: .leading, spacing: 10) {
          SectionLabel(l.docChooseFileLabel, systemImage: "folder.badge.plus")
          Button {
            OpenDeafHaptics.impact(.light)
            showFileImporter = true
          } label: {
            HStack(spacing: 12) {
              Image(systemName: selectedFileURL == nil ? "doc.badge.arrow.up" : "doc.fill")
                .font(.system(size: 22, weight: .semibold))
                .foregroundStyle(theme.neuralInk)
                .frame(width: 44, height: 44)
                .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(theme.neural.opacity(0.14)))
              VStack(alignment: .leading, spacing: 2) {
                Text(selectedFileName ?? l.docChooseFilePlaceholder)
                  .font(.system(size: 14, weight: .semibold))
                  .foregroundStyle(theme.textPrimary)
                  .lineLimit(2)
                if let bytes = selectedFileBytes {
                  Text(ByteCountFormatter.string(fromByteCount: Int64(bytes), countStyle: .file))
                    .font(OpenDeafType.monoSmall)
                    .foregroundStyle(theme.neuralInk)
                } else {
                  Text(l.docChooseFileHint)
                    .font(.system(size: 12))
                    .foregroundStyle(theme.textTertiary)
                }
              }
              Spacer()
              Image(systemName: "chevron.right")
                .font(.system(size: 12, weight: .bold))
                .foregroundStyle(theme.textTertiary)
            }
            .padding(12)
            .background(RoundedRectangle(cornerRadius: 16, style: .continuous).fill(theme.cardRaised))
            .overlay(
              RoundedRectangle(cornerRadius: 16, style: .continuous)
                .strokeBorder(selectedFileURL != nil ? theme.neural.opacity(0.55) : theme.stroke, lineWidth: 1)
            )
          }
          .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.97, haptic: nil))
        }
      }

      VStack(alignment: .leading, spacing: 8) {
        SectionLabel(l.docDomainLabel, systemImage: "tag")
        PillSegmentedControl(
          items: DocDomain.allCases,
          selection: domain,
          tint: theme.neural,
          title: { l.docDomainTitle($0) },
          onSelect: { next in
            domain = next
            if next.isHighStakesDefault { civicStrict = true }
          }
        )
      }

      Toggle(isOn: $civicStrict) {
        VStack(alignment: .leading, spacing: 2) {
          Text(l.docStrictTitle)
            .font(.system(size: 14, weight: .semibold))
            .foregroundStyle(theme.textPrimary)
          Text(l.docStrictDesc)
            .font(.system(size: 12))
            .foregroundStyle(theme.textSecondary)
        }
      }
      .tint(theme.isLight ? theme.textPrimary : theme.neural)

      Button {
        OpenDeafHaptics.impact(.medium)
        runTranslation()
      } label: {
        HStack(spacing: 8) {
          if isTranslating {
            ProgressView()
              .controlSize(.small)
              .tint(theme.inverseText)
            Text(l.docTranslating)
          } else {
            Image(systemName: "sparkles")
            Text(inputMode == .paste ? l.docTranslateButtonPaste : l.docTranslateButtonUpload)
          }
        }
        .font(.system(size: 15, weight: .bold))
        .foregroundStyle(theme.inverseText)
        .frame(maxWidth: .infinity)
        .frame(height: 48)
        .background(
          RoundedRectangle(cornerRadius: 16, style: .continuous)
            .fill(theme.isLight ? theme.textPrimary : theme.neural)
        )
      }
      .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.97, haptic: nil))
      .disabled(!canSubmit || isTranslating || vm.offlineBundleManager.offlineModeEnabled)
    }
    .glassCard(cornerRadius: 24, padding: 16)
  }

  private var canSubmit: Bool {
    switch inputMode {
    case .paste:
      return !pastedText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    case .upload:
      return selectedFileURL != nil
    }
  }

  // MARK: - Results

  @ViewBuilder
  private func resultsSection(_ res: DocTranslateResponse) -> some View {
    VStack(alignment: .leading, spacing: 12) {
      if res.isHighStakes || res.abstain {
        highStakesBanner(res)
      }

      if res.piiSpanCount > 0 {
        piiRedactionBanner(count: res.piiSpanCount)
      }

      summaryMetricsCard(res)

      if !res.verification.violations.isEmpty {
        violationsCard(res.verification.violations)
      }

      HStack {
        SectionLabel(l.docClausesHeading(count: res.clauses.count), systemImage: "list.bullet.rectangle")
        Spacer()
        Text(res.signLanguage.uppercased())
          .font(OpenDeafType.monoSmall)
          .foregroundStyle(theme.neuralInk)
      }
      .padding(.horizontal, 4)

      ForEach(Array(res.clauses.enumerated()), id: \.element.id) { index, clause in
        clauseCard(clause, index: index, response: res)
      }
    }
  }

  private func highStakesBanner(_ res: DocTranslateResponse) -> some View {
    HStack(alignment: .top, spacing: 12) {
      Image(systemName: res.abstain ? "hand.raised.slash.fill" : "exclamationmark.shield.fill")
        .font(.system(size: 18, weight: .bold))
        .foregroundStyle(Color.white)
        .frame(width: 36, height: 36)
        .background(RoundedRectangle(cornerRadius: 11, style: .continuous).fill(theme.crimson))
      VStack(alignment: .leading, spacing: 4) {
        Text(res.abstain ? l.docHighStakesAbstainTitle : l.docHighStakesNoticeTitle)
          .font(.system(size: 14, weight: .heavy))
          .foregroundStyle(theme.crimsonInk)
        if res.abstain, let reason = res.abstainReason, !reason.isEmpty {
          Text(l.t("攔截原因", "拦截原因", "Reason") + " · " + reason)
            .font(.system(size: 12, weight: .semibold, design: .monospaced))
            .foregroundStyle(theme.textPrimary)
            .fixedSize(horizontal: false, vertical: true)
        }
        Text(res.abstain ? l.interpreterReminderBody : l.criticalDetailsFootnote)
        .font(.system(size: 12, weight: .medium))
        .foregroundStyle(theme.textSecondary)
        .fixedSize(horizontal: false, vertical: true)
      }
      Spacer(minLength: 0)
    }
    .padding(14)
    .background(RoundedRectangle(cornerRadius: 18, style: .continuous).fill(theme.crimson.opacity(theme.isLight ? 0.08 : 0.14)))
    .overlay(RoundedRectangle(cornerRadius: 18, style: .continuous).strokeBorder(theme.crimson.opacity(0.45), lineWidth: 1.25))
  }

  private func piiRedactionBanner(count: Int) -> some View {
    HStack(spacing: 10) {
      Image(systemName: "eye.slash.fill")
        .font(.system(size: 15, weight: .bold))
        .foregroundStyle(theme.amberInk)
        .frame(width: 32, height: 32)
        .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(theme.amber.opacity(0.16)))
      VStack(alignment: .leading, spacing: 2) {
        Text(l.docPiiBannerTitle)
          .font(.system(size: 13, weight: .bold))
          .foregroundStyle(theme.amberInk)
        Text(l.docPiiDetail(count: count))
          .font(.system(size: 12, weight: .medium))
          .foregroundStyle(theme.textSecondary)
          .fixedSize(horizontal: false, vertical: true)
      }
      Spacer(minLength: 0)
    }
    .padding(12)
    .background(RoundedRectangle(cornerRadius: 16, style: .continuous).fill(theme.amber.opacity(0.1)))
    .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).strokeBorder(theme.amber.opacity(0.35), lineWidth: 1))
  }

  private func summaryMetricsCard(_ res: DocTranslateResponse) -> some View {
    VStack(alignment: .leading, spacing: 10) {
      HStack {
        SectionLabel(l.t("核驗摘要", "核验摘要", "Verification") + " · " + res.sourceFormat.uppercased(), systemImage: "checkmark.seal")
        Spacer()
        TagChip(
          res.verification.passed ? l.t("V1–V6 通過", "V1–V6 通过", "V1–V6 passed") : l.t("核驗未通過", "核验未通过", "Check failed"),
          systemImage: res.verification.passed ? "checkmark.circle.fill" : "exclamationmark.triangle.fill",
          tint: res.verification.passed ? theme.personalInk : theme.crimsonInk
        )
      }

      LazyVGrid(columns: [GridItem(.adaptive(minimum: 110), spacing: 8)], spacing: 8) {
        summaryStatTile(title: l.t("分句數", "分句数", "Clauses"), value: "\(res.clauses.count)")
        summaryStatTile(title: l.t("耗時", "耗时", "Time"), value: String(format: "%.0f ms", res.latencyMs))
        summaryStatTile(title: l.t("規劃層", "规划层", "Planner"), value: shortTierName(res.tierUsed))
        summaryStatTile(title: l.t("精確數量", "精确数量", "Quantities"), value: "\(res.quantities.count)")
      }

      if let escReason = res.escalationReason, !escReason.isEmpty {
        Text(l.t("已升級", "已升级", "Escalated") + " · " + (res.escalatedFrom ?? res.initialTier) + " · " + escReason)
          .font(OpenDeafType.monoSmall)
          .foregroundStyle(theme.amberInk)
      }
    }
    .glassCard(cornerRadius: 20, padding: 14)
  }

  private func summaryStatTile(title: String, value: String) -> some View {
    VStack(alignment: .leading, spacing: 4) {
      Text(title)
        .font(OpenDeafType.label)
        .foregroundStyle(theme.textTertiary)
      Text(value)
        .font(.system(size: 16, weight: .bold, design: .monospaced))
        .foregroundStyle(theme.textPrimary)
        .lineLimit(1)
        .minimumScaleFactor(0.75)
    }
    .frame(maxWidth: .infinity, alignment: .leading)
    .padding(10)
    .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(theme.cardRaised))
    .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous).strokeBorder(theme.stroke, lineWidth: 1))
  }

  private func violationsCard(_ violations: [DocVerificationViolation]) -> some View {
    VStack(alignment: .leading, spacing: 8) {
      SectionLabel(l.t("核驗違規項目", "核验违规项目", "Verification issues"), systemImage: "exclamationmark.octagon", tint: theme.crimsonInk)
      ForEach(violations) { v in
        VStack(alignment: .leading, spacing: 2) {
          Text("\(v.rule) · \(v.code)")
            .font(OpenDeafType.monoSmall)
            .foregroundStyle(theme.crimsonInk)
          Text(v.message)
            .font(.system(size: 12, weight: .medium))
            .foregroundStyle(theme.textSecondary)
            .fixedSize(horizontal: false, vertical: true)
        }
      }
    }
    .glassCard(cornerRadius: 18, padding: 14, tint: theme.crimson)
  }

  private func clauseCard(_ clause: DocClausePlanV2, index: Int, response: DocTranslateResponse) -> some View {
    let statusTint = statusColor(clause.status6)
    let canPlay = !response.abstain && response.verification.passed && clause.streamPayload != nil
    let nmmCues = l.cues(clause.nmmControls)

    return VStack(alignment: .leading, spacing: 10) {
      HStack(spacing: 8) {
        Text("#\(index + 1)")
          .font(OpenDeafType.monoSmall)
          .foregroundStyle(theme.textTertiary)

        HStack(spacing: 4) {
          Image(systemName: clause.status6.systemImage)
            .font(.system(size: 10, weight: .bold))
          Text(l.clauseStatus(clause.status6))
            .font(.system(size: 11, weight: .bold, design: .monospaced))
        }
        .foregroundStyle(statusTint)
        .padding(.horizontal, 9)
        .padding(.vertical, 4)
        .background(Capsule().fill(statusTint.opacity(0.14)))
        .overlay(Capsule().strokeBorder(statusTint.opacity(0.4), lineWidth: 1))

        if clause.relation != "NONE" && clause.relation != "ROOT" {
          TagChip(clause.relation, tint: theme.textSecondary)
        }

        Spacer(minLength: 4)

        Text("[\(clause.sourceSpan.lo)–\(clause.sourceSpan.hi)]")
          .font(OpenDeafType.monoSmall)
          .foregroundStyle(theme.textTertiary)
      }

      Text(clause.text)
        .font(.system(size: 16, weight: .semibold))
        .foregroundStyle(theme.textPrimary)
        .fixedSize(horizontal: false, vertical: true)
        .textSelection(.enabled)

      if !clause.quantities.isEmpty {
        ScrollView(.horizontal, showsIndicators: false) {
          HStack(spacing: 6) {
            ForEach(clause.quantities) { q in
              HStack(spacing: 5) {
                Text(l.quantityLabel(q.kind))
                  .font(.system(size: 10, weight: .bold))
                  .foregroundStyle(theme.inverseText)
                  .padding(.horizontal, 6)
                  .padding(.vertical, 2)
                  .background(Capsule().fill(theme.isLight ? theme.textPrimary : theme.neural))
                Text(q.formattedExactSummary)
                  .font(.system(size: 12, weight: .bold, design: .monospaced))
                  .foregroundStyle(theme.textPrimary)
                if !q.glosses.isEmpty {
                  Text("(\(q.glosses.joined(separator: " ")))")
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(theme.textSecondary)
                }
              }
              .padding(.horizontal, 8)
              .padding(.vertical, 5)
              .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(theme.neural.opacity(0.1)))
              .overlay(RoundedRectangle(cornerRadius: 10, style: .continuous).strokeBorder(theme.neural.opacity(0.3), lineWidth: 1))
            }
          }
        }
      }

      if !nmmCues.isEmpty || (clause.nmmControls.signLanguage == "hksl" && !clause.nmmControls.useHeadshake && clause.status6 != .asserted) {
        ScrollView(.horizontal, showsIndicators: false) {
          HStack(spacing: 6) {
            ForEach(nmmCues, id: \.self) { cue in
              TagChip(cue, systemImage: "face.smiling", tint: theme.amberInk)
            }
            if clause.nmmControls.signLanguage == "hksl" && !clause.nmmControls.useHeadshake && clause.status6 != .asserted {
              TagChip(l.t("HKSL 無搖頭安全 ✓", "HKSL 无摇头", "HKSL · No headshake"), systemImage: "checkmark", tint: theme.personalInk)
            }
          }
        }
      }

      if !clause.directionalArcs.isEmpty {
        HStack(spacing: 6) {
          ForEach(clause.directionalArcs) { arc in
            let actor = arc.actorSurface ?? arc.actorLocus
            let recipient = arc.recipientSurface ?? arc.recipientLocus
            TagChip("\(actor) —\(arc.verbGloss)→ \(recipient)", systemImage: "arrow.right", tint: theme.neuralInk)
          }
        }
      }

      if !clause.glossTokens.isEmpty {
        Text(clause.glossTokens.joined(separator: " · "))
          .font(OpenDeafType.monoSmall)
          .foregroundStyle(theme.textSecondary)
          .fixedSize(horizontal: false, vertical: true)
      }

      Button {
        OpenDeafHaptics.impact(.medium)
        vm.playDocumentClause(clause, signLanguageCode: response.signLanguage)
        dismiss()
      } label: {
        HStack(spacing: 6) {
          Image(systemName: canPlay ? "play.fill" : "hand.raised.slash")
            .font(.system(size: 12, weight: .bold))
          Text(canPlay ? l.docPlayClauseButton : l.docBlockedClauseButton)
            .font(.system(size: 13, weight: .bold))
        }
        .foregroundStyle(canPlay ? theme.inverseText : theme.textTertiary)
        .frame(maxWidth: .infinity)
        .frame(minHeight: 44)
        .background(
          RoundedRectangle(cornerRadius: 12, style: .continuous)
            .fill(canPlay ? (theme.isLight ? theme.textPrimary : theme.neural) : theme.cardRaised)
        )
      }
      .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.96, haptic: nil))
      .disabled(!canPlay)
    }
    .padding(.leading, CGFloat(min(clause.nestingDepth, 3) * 10))
    .glassCard(cornerRadius: 20, padding: 14, tint: clause.status6 == .prohibited ? theme.crimson : nil)
  }

  private func errorBanner(_ message: String) -> some View {
    HStack(spacing: 10) {
      Image(systemName: "exclamationmark.triangle.fill")
        .foregroundStyle(theme.crimsonInk)
      Text(message)
        .font(.system(size: 13, weight: .medium))
        .foregroundStyle(theme.textPrimary)
        .fixedSize(horizontal: false, vertical: true)
      Spacer(minLength: 0)
    }
    .padding(12)
    .background(RoundedRectangle(cornerRadius: 14, style: .continuous).fill(theme.crimson.opacity(0.12)))
    .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous).strokeBorder(theme.crimson.opacity(0.35), lineWidth: 1))
  }

  // MARK: - Helpers & Actions

  private func statusColor(_ status: ClauseStatus6) -> Color {
    switch status {
    case .asserted: return theme.personalInk
    case .negated: return theme.crimsonInk
    case .notYet: return theme.amberInk
    case .prohibited: return theme.crimson
    case .notRequired: return theme.neuralInk
    case .unspecified: return theme.slate
    }
  }

  private func shortTierName(_ tier: String) -> String {
    switch tier {
    case "tier0_deterministic": return "Tier 0"
    case "tier1_edge_r30m17": return "Tier 1 Edge"
    case "tier2_pro_doc": return "Tier 2 Pro"
    default: return tier
    }
  }

  private func handleFileImport(_ selection: Result<[URL], Error>) {
    switch selection {
    case .success(let urls):
      guard let url = urls.first else { return }
      result = nil
      selectedFileURL = url
      selectedFileName = url.lastPathComponent
      let scoped = url.startAccessingSecurityScopedResource()
      defer { if scoped { url.stopAccessingSecurityScopedResource() } }
      let values = try? url.resourceValues(forKeys: [.fileSizeKey])
      selectedFileBytes = values?.fileSize
      translationError = nil
    case .failure(let error):
      translationError = error
    }
  }

  private func runTranslation() {
    translateTask?.cancel()
    translationError = nil
    isTranslating = true

    let serverURL = vm.serverURL
    let client = vm.docTranslateClient
    let signLang = vm.signLanguage
    let activeDomain = domain
    let isStrict = civicStrict
    let mode = inputMode
    let text = pastedText
    let fileURL = selectedFileURL

    translateTask = Task {
      defer { if !Task.isCancelled { isTranslating = false } }
      do {
        let response: DocTranslateResponse
        switch mode {
        case .paste:
          response = try await client.translateDocument(
            serverURL: serverURL,
            text: text,
            signLanguage: signLang,
            domain: activeDomain,
            civicStrict: isStrict
          )
        case .upload:
          guard let fileURL else { throw DocTranslateError.emptyInput }
          response = try await client.uploadDocument(
            serverURL: serverURL,
            fileURL: fileURL,
            signLanguage: signLang,
            domain: activeDomain,
            civicStrict: isStrict
          )
        }
        guard !Task.isCancelled else { return }
        withAnimation(.spring(response: 0.4, dampingFraction: 0.85)) {
          result = response
        }
        OpenDeafHaptics.notification(response.abstain ? .warning : .success)
      } catch is CancellationError {
        return
      } catch {
        guard !Task.isCancelled else { return }
        translationError = error
        OpenDeafHaptics.notification(.error)
      }
    }
  }
}

struct ScanPhotoButton: View {
  @EnvironmentObject private var vm: AppViewModel
  @Environment(\.odTheme) private var theme
  @Environment(\.odLang) private var lang
  let onScan: (ScannedTextResult, Bool) -> Void
  @State private var allowSpark = false
  @State private var selection: PhotosPickerItem?
  @State private var camera = false
  @State private var library = false
  @State private var busy = false
  @State private var failure: String?
  @State private var work: Task<Void, Never>?

  private var l: L10n { L10n(lang) }

  var body: some View {
    Menu {
      Section(l.scanOnDeviceSection) { sources(sendText: false) }
      if vm.activeEngineMode == .sparkPro && vm.health.reachable {
        Menu(l.scanSendToSparkMenu) { sources(sendText: true) }
      }
    } label: {
      Group {
        if busy {
          ProgressView().controlSize(.mini)
        } else {
          Image(systemName: "camera.viewfinder")
            .font(.system(size: 20, weight: .medium))
            .foregroundStyle(theme.textPrimary)
        }
      }
      .frame(width: 44, height: 44)
      .contentShape(Rectangle())
    }
    .accessibilityLabel(l.scanTextTitle)
    .disabled(busy)
    .photosPicker(isPresented: $library, selection: $selection, matching: .images)
    .onChange(of: selection) { _, item in
      guard let item else { return }
      selection = nil
      read {
        guard let data = try await item.loadTransferable(type: Data.self) else {
          throw VisionTextScanner.ScanError.invalid
        }
        return try VisionTextScanner.scan(data)
      }
    }
    .sheet(isPresented: $camera) {
      TextCamera { image in
        camera = false
        if let image {
          read {
            guard let cgImage = image.cgImage else { throw VisionTextScanner.ScanError.invalid }
            return try VisionTextScanner.scan(cgImage, orientation: image.exifOrientation)
          }
        }
      }
    }
    .alert(l.scanTextTitle, isPresented: Binding(get: { failure != nil }, set: { if !$0 { failure = nil } })) {
      Button(l.ok) { failure = nil }
    } message: { Text(failure ?? "") }
    .onDisappear { work?.cancel() }
  }

  @ViewBuilder private func sources(sendText: Bool) -> some View {
    Button(l.choosePhoto, systemImage: "photo") {
      allowSpark = sendText
      library = true
    }
    if UIImagePickerController.isSourceTypeAvailable(.camera) {
      Button(l.takePhoto, systemImage: "camera") {
        allowSpark = sendText
        Task {
          if await AVCaptureDevice.requestAccess(for: .video) {
            camera = true
          } else {
            failure = l.scanCameraPermissionDenied
          }
        }
      }
    }
  }

  private func read(_ recognize: @escaping @Sendable () async throws -> ScannedTextResult) {
    busy = true
    work = Task { @MainActor in
      defer { busy = false }
      do {
        let result = try await Task.detached(priority: .userInitiated, operation: recognize).value
        guard !Task.isCancelled else { return }
        onScan(result, allowSpark)
      } catch {
        if !Task.isCancelled {
          failure = (error as? VisionTextScanner.ScanError) == .blank
            ? l.t("未能辨識文字，請靠近再影。", "未能识别文字，请靠近重拍。", "No clear text. Move closer and try again.")
            : l.t("未能讀取相片，請再試。", "无法读取照片，请重试。", "Couldn’t read this photo. Try again.")
        }
      }
    }
  }
}

private struct TextCamera: UIViewControllerRepresentable {
  let finish: (UIImage?) -> Void

  final class Coordinator: NSObject, UIImagePickerControllerDelegate, UINavigationControllerDelegate {
    let finish: (UIImage?) -> Void
    init(_ finish: @escaping (UIImage?) -> Void) { self.finish = finish }
    func imagePickerControllerDidCancel(_ picker: UIImagePickerController) { finish(nil) }
    func imagePickerController(_ picker: UIImagePickerController,
                               didFinishPickingMediaWithInfo info: [UIImagePickerController.InfoKey: Any]) {
      finish(info[.originalImage] as? UIImage)
    }
  }

  func makeCoordinator() -> Coordinator { Coordinator(finish) }
  func makeUIViewController(context: Context) -> UIImagePickerController {
    let picker = UIImagePickerController()
    picker.sourceType = .camera
    picker.delegate = context.coordinator
    return picker
  }
  func updateUIViewController(_ picker: UIImagePickerController, context: Context) {}
}

private extension UIImage {
  var exifOrientation: CGImagePropertyOrientation {
    switch imageOrientation {
    case .up: .up
    case .down: .down
    case .left: .left
    case .right: .right
    case .upMirrored: .upMirrored
    case .downMirrored: .downMirrored
    case .leftMirrored: .leftMirrored
    case .rightMirrored: .rightMirrored
    @unknown default: .up
    }
  }
}
