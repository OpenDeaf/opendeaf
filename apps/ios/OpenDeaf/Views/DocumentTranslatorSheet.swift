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
  @Environment(\.dismiss) private var dismiss

  private enum InputMode: String, CaseIterable, Hashable {
    case paste = "貼上文字"
    case upload = "上載文件"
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
  @State private var errorMessage: String?
  @State private var translateTask: Task<Void, Never>?

  private static let allowedDocumentTypes: [UTType] = {
    var types: [UTType] = [.pdf, .plainText, .html, .utf8PlainText]
    if let docx = UTType(filenameExtension: "docx") { types.append(docx) }
    if let md = UTType(filenameExtension: "md") { types.append(md) }
    if let markdown = UTType(filenameExtension: "markdown") { types.append(markdown) }
    return types
  }()

  private static let sampleNotices: [(title: String, domain: DocDomain, strict: Bool, text: String)] = [
    (
      "長者津貼通告",
      .civic,
      true,
      "# 香港特區政府長者津貼通告\n\n本計劃不斷進步，每名合資格長者可獲 HK$12,500 津貼。\n現時仲未截止，長者唔使親身排隊，查詢請致電 1823。"
    ),
    (
      "醫院轉介通知",
      .medical,
      true,
      "病人畀醫生轉介到專科門診覆診，請於 2026年5月15日 上午 9:30 到達。\n覆診前 8 小時不得進食，但唔使停服日常降血壓藥。"
    ),
    (
      "港聞天氣消息",
      .news,
      false,
      "今日天氣幾好，市民可以去公園散步。\n港鐵維持正常班次，車費維持 HK$12，恒指上升 15.5%。"
    ),
  ]

  var body: some View {
    NavigationStack {
      ScrollView {
        VStack(alignment: .leading, spacing: 16) {
          headerStatusCard

          if vm.offlineBundleManager.offlineModeEnabled {
            offlineModeNoticeCard
          }

          inputCard

          if let errorMessage {
            errorBanner(errorMessage)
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
      .navigationTitle("文件 / PDF 手語翻譯")
      .navigationBarTitleDisplayMode(.inline)
      .toolbar {
        ToolbarItem(placement: .topBarLeading) {
          if let health = docHealth, health.isHealthy {
            TagChip("Clean-Room V3", systemImage: "checkmark.seal.fill", tint: theme.personalInk)
          }
        }
        ToolbarItem(placement: .topBarTrailing) {
          Button("完成") {
            translateTask?.cancel()
            dismiss()
          }
          .font(.system(size: 16, weight: .semibold))
          .foregroundStyle(theme.neuralInk)
        }
      }
    }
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
          Text("香港政府通告 · 醫療單張 · 新聞文件")
            .font(.system(size: 15, weight: .bold))
            .foregroundStyle(theme.textPrimary)
          Text("支援 PDF、DOCX、TXT、MD、HTML · 精確數值 + 六態否定 + V1–V6 雙向核驗")
            .font(.system(size: 12, weight: .medium))
            .foregroundStyle(theme.textSecondary)
            .fixedSize(horizontal: false, vertical: true)
        }
      }
      if let health = docHealth {
        HStack(spacing: 6) {
          TagChip(health.licenseFirewall, systemImage: "lock.shield", tint: theme.neuralInk)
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
        Text("飛行離線模式已開啟")
          .font(.system(size: 13, weight: .bold))
          .foregroundStyle(theme.amberInk)
        Text(
          vm.offlineBundleManager.canSynthesizeOffline
            ? "整份 PDF/DOCX 雲端核驗需要連接 Bridge 伺服器；您可直接於主舞台輸入或貼上單句，系統將透過本機 CoreML (ANE) 離線合成 3D 香港手語。"
            : "文件上載與多句 V1–V6 雲端核驗需要連接 Bridge 伺服器；您仍可於設定中暫時關閉離線模式，或安裝已驗證 .opendeaf 模型包於主舞台離線合成。"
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
        title: { $0.rawValue },
        onSelect: { inputMode = $0 }
      )

      if inputMode == .paste {
        VStack(alignment: .leading, spacing: 8) {
          HStack {
            SectionLabel("文件原文", systemImage: "text.alignleft")
            Spacer()
            if !pastedText.isEmpty {
              Button("清除") {
                pastedText = ""
                result = nil
                errorMessage = nil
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
              Text("貼上政府通告、醫院覆診信、新聞或 Markdown / HTML 文件…")
                .font(.system(size: 14))
                .foregroundStyle(theme.textTertiary)
                .padding(.horizontal, 13)
                .padding(.vertical, 16)
                .allowsHitTesting(false)
            }
          }
          .background(RoundedRectangle(cornerRadius: 14, style: .continuous).fill(theme.isLight ? theme.canvas : theme.canvasDeep.opacity(0.85)))
          .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous).strokeBorder(theme.stroke, lineWidth: 1))

          ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 8) {
              ForEach(Self.sampleNotices, id: \.title) { sample in
                Button {
                  OpenDeafHaptics.selection()
                  pastedText = sample.text
                  domain = sample.domain
                  civicStrict = sample.strict
                  errorMessage = nil
                } label: {
                  Label(sample.title, systemImage: "doc.badge.plus")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(theme.neuralInk)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .background(Capsule().fill(theme.neural.opacity(0.12)))
                    .overlay(Capsule().strokeBorder(theme.neural.opacity(0.35), lineWidth: 1))
                }
                .buttonStyle(TactileSpringButtonStyle(pressedScale: 0.94, haptic: nil))
              }
            }
          }
          .scrollClipDisabled()
        }
      } else {
        VStack(alignment: .leading, spacing: 10) {
          SectionLabel("選擇檔案（≤ 10 MB）", systemImage: "folder.badge.plus")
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
                Text(selectedFileName ?? "選擇 PDF / DOCX / TXT / MD / HTML 檔案")
                  .font(.system(size: 14, weight: .semibold))
                  .foregroundStyle(theme.textPrimary)
                  .lineLimit(1)
                if let bytes = selectedFileBytes {
                  Text(ByteCountFormatter.string(fromByteCount: Int64(bytes), countStyle: .file))
                    .font(OpenDeafType.monoSmall)
                    .foregroundStyle(theme.neuralInk)
                } else {
                  Text("點擊瀏覽「檔案」App · 支援純淨 Apache-2.0 解析")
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
        SectionLabel("文件類別", systemImage: "tag")
        PillSegmentedControl(
          items: DocDomain.allCases,
          selection: domain,
          tint: theme.neural,
          title: { $0.displayTitle },
          onSelect: { next in
            domain = next
            if next.isHighStakesDefault { civicStrict = true }
          }
        )
      }

      Toggle(isOn: $civicStrict) {
        VStack(alignment: .leading, spacing: 2) {
          Text("嚴格政務 / 高風險核驗 (Civic Strict)")
            .font(.system(size: 14, weight: .semibold))
            .foregroundStyle(theme.textPrimary)
          Text("強制升級至 Tier 2 Pro 並啟用 Fail-Closed 雙語衝突與歧義攔截")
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
            Text("正在解析與核驗 V1–V6…")
          } else {
            Image(systemName: "sparkles")
            Text(inputMode == .paste ? "翻譯為 HKSL 結構化手語計劃" : "上載並翻譯文件")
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
        SectionLabel("分段手語計劃 (\(res.clauses.count) 句)", systemImage: "list.bullet.rectangle")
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
        Text(res.abstain ? "高風險內容已自動攔截（Fail-Closed）" : "高風險政務／醫療／法律文件提醒")
          .font(.system(size: 14, weight: .heavy))
          .foregroundStyle(theme.crimsonInk)
        if res.abstain, let reason = res.abstainReason, !reason.isEmpty {
          Text("攔截原因：\(reason)")
            .font(.system(size: 12, weight: .semibold, design: .monospaced))
            .foregroundStyle(theme.textPrimary)
            .fixedSize(horizontal: false, vertical: true)
        }
        Text(
          res.abstain
            ? "為保障準確性，系統已停止輸出 3D 動畫影格（frames = 0）。請以文字核對原文並由香港註冊手語傳譯員確認。"
            : "此文件屬高風險範疇（\(res.domain)），播放手語時請同時核對原文數值、日期及法律條款，必要時諮詢註冊手語傳譯員。"
        )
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
        Text("私隱保護已啟用 (PCPD)")
          .font(.system(size: 13, weight: .bold))
          .foregroundStyle(theme.amberInk)
        Text("已自動偵測並遮蔽 \(count) 處個人識別資料（如香港身份證、私人電話等），原文雜湊仍保留供核驗。")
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
        SectionLabel("核驗摘要 · \(res.sourceFormat.uppercased())", systemImage: "checkmark.seal")
        Spacer()
        TagChip(
          res.verification.passed ? "V1–V6 通過" : "V1–V6 有違規",
          systemImage: res.verification.passed ? "checkmark.circle.fill" : "exclamationmark.triangle.fill",
          tint: res.verification.passed ? theme.personalInk : theme.crimsonInk
        )
      }

      LazyVGrid(columns: [GridItem(.adaptive(minimum: 110), spacing: 8)], spacing: 8) {
        summaryStatTile(title: "分句數", value: "\(res.clauses.count)")
        summaryStatTile(title: "耗時", value: String(format: "%.0f ms", res.latencyMs))
        summaryStatTile(title: "規劃層", value: shortTierName(res.tierUsed))
        summaryStatTile(title: "精確數量", value: "\(res.quantities.count)")
      }

      if let escReason = res.escalationReason, !escReason.isEmpty {
        Text("已由 \(res.escalatedFrom ?? res.initialTier) 自動升級：\(escReason)")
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
      SectionLabel("核驗違規項目", systemImage: "exclamationmark.octagon", tint: theme.crimsonInk)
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
    let canPlay = !response.abstain && clause.streamPayload != nil
    let nmmCues = clause.nmmControls.activeCues

    return VStack(alignment: .leading, spacing: 10) {
      HStack(spacing: 8) {
        Text("#\(index + 1)")
          .font(OpenDeafType.monoSmall)
          .foregroundStyle(theme.textTertiary)

        HStack(spacing: 4) {
          Image(systemName: clause.status6.systemImage)
            .font(.system(size: 10, weight: .bold))
          Text(clause.status6.badgeText)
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
                Text(q.kindLabel)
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
        .scrollClipDisabled()
      }

      if !nmmCues.isEmpty || (clause.nmmControls.signLanguage == "hksl" && !clause.nmmControls.useHeadshake && clause.status6 != .asserted) {
        ScrollView(.horizontal, showsIndicators: false) {
          HStack(spacing: 6) {
            ForEach(nmmCues, id: \.self) { cue in
              TagChip(cue, systemImage: "face.smiling", tint: theme.amberInk)
            }
            if clause.nmmControls.signLanguage == "hksl" && !clause.nmmControls.useHeadshake && clause.status6 != .asserted {
              TagChip("HKSL 無搖頭安全 ✓", systemImage: "checkmark", tint: theme.personalInk)
            }
          }
        }
        .scrollClipDisabled()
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
          Text(canPlay ? "用 3D 手語播放" : "已攔截 · 僅供文字閱覽")
            .font(.system(size: 13, weight: .bold))
        }
        .foregroundStyle(canPlay ? theme.inverseText : theme.textTertiary)
        .frame(maxWidth: .infinity)
        .frame(height: 40)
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
      selectedFileURL = url
      selectedFileName = url.lastPathComponent
      let scoped = url.startAccessingSecurityScopedResource()
      defer { if scoped { url.stopAccessingSecurityScopedResource() } }
      let values = try? url.resourceValues(forKeys: [.fileSizeKey])
      selectedFileBytes = values?.fileSize
      errorMessage = nil
    case .failure(let error):
      errorMessage = error.localizedDescription
    }
  }

  private func runTranslation() {
    translateTask?.cancel()
    errorMessage = nil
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
        errorMessage = error.localizedDescription
        OpenDeafHaptics.notification(.error)
      }
    }
  }
}
