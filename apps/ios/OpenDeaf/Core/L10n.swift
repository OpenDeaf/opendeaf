import SwiftUI

// MARK: - Persistent App Interface Language

/// User-selectable interface language persisted in `UserDefaults`.
/// Updates every visible string across OpenDeaf live without restarting.
public enum AppLanguage: String, CaseIterable, Codable, Identifiable, Sendable {
  case zhHant = "zh-Hant"
  case zhHans = "zh-Hans"
  case en = "en"

  public static let defaultsKey = "OpenDeaf.appLanguage"

  public var id: String { rawValue }

  /// Native endonym displayed in the Settings language switcher.
  public var nativeName: String {
    switch self {
    case .zhHant: return "繁體中文"
    case .zhHans: return "简体中文"
    case .en: return "English"
    }
  }

  /// Short label for compact controls.
  public var shortLabel: String {
    switch self {
    case .zhHant: return "繁體"
    case .zhHans: return "简体"
    case .en: return "EN"
    }
  }

  public static func load(from defaults: UserDefaults = .standard) -> AppLanguage {
    if let raw = defaults.string(forKey: defaultsKey),
      let parsed = AppLanguage(rawValue: raw)
    {
      return parsed
    }
    return .zhHant
  }

  public func save(to defaults: UserDefaults = .standard) {
    defaults.set(rawValue, forKey: Self.defaultsKey)
  }
}

// MARK: - SwiftUI Environment Integration

private struct OpenDeafLanguageKey: EnvironmentKey {
  static let defaultValue: AppLanguage = .zhHant
}

extension EnvironmentValues {
  public var odLang: AppLanguage {
    get { self[OpenDeafLanguageKey.self] }
    set { self[OpenDeafLanguageKey.self] = newValue }
  }
}

// MARK: - Zero-Boilerplate Localization Helper

/// Lightweight, deterministic trilingual localization catalog (`zh-Hant` · `zh-Hans` · `en`).
public struct L10n: Equatable, Sendable {
  public let language: AppLanguage

  public init(_ language: AppLanguage) {
    self.language = language
  }

  /// Concise inline trilingual selector.
  public func t(_ zhHant: String, _ zhHans: String, _ en: String) -> String {
    switch language {
    case .zhHant: return zhHant
    case .zhHans: return zhHans
    case .en: return en
    }
  }

  public var position: String { t("播放位置", "播放位置", "Playback position") }
  public var privateEngine: String {
    t("手語在本機生成，相片亦只會在本機辨識。", "手语在本机生成，照片也只在本机识别。", "Signing and photo recognition run on this iPhone.")
  }
  public var remoteEngine: String {
    t("文字和上載的文件會傳送到你選擇的 Spark 伺服器。相片只在本機處理，分享掃描文字前需你同意。", "文字和上传的文件会发送到你选择的 Spark 服务器。照片只在本机处理，分享扫描文字前需你同意。", "Spark receives messages and uploaded files. Photos stay on this device. Scanned text is shared only when you choose Spark.")
  }
  func moreStickers(_ count: Int) -> String {
    t("還需 \(count) 個貼圖", "还需 \(count) 个贴纸", "Save \(count) more for WhatsApp")
  }

  func exportDescription(_ format: SignExportFormat) -> String {
    switch format {
    case .whatsappSticker: t("512×512 動態 WebP · WhatsApp 貼圖包", "512×512 动态 WebP · WhatsApp 贴纸包", format.detailSubtitle)
    case .whatsappMP4: t("無聲 MP4 · WhatsApp GIF", "无声 MP4 · WhatsApp GIF", format.detailSubtitle)
    case .animatedGIF: t("循環 GIF · 相簿及 iMessage", "循环 GIF · 相册和 iMessage", format.detailSubtitle)
    }
  }

  public func signBadge(_ language: SignLanguage) -> String {
    language == .family ? t("家庭", "家庭", "Family") : language.nativeBadge
  }

  public func scriptName(_ script: WrittenScript) -> String {
    switch script {
    case .zhHantHK: t("繁體粵文", "繁体粤文", "Traditional")
    case .zhHans: t("簡體中文", "简体中文", "Simplified")
    case .en: t("英文", "英文", "English")
    }
  }

  // MARK: - Common Actions

  public var done: String { t("完成", "完成", "Done") }
  public var cancel: String { t("取消", "取消", "Cancel") }
  public var close: String { t("關閉", "关闭", "Close") }
  public var clear: String { t("清除", "清除", "Clear") }
  public var reset: String { t("重設", "重置", "Reset") }
  public var edit: String { t("更改", "修改", "Edit") }
  public var connect: String { t("連線", "连接", "Connect") }
  public var ok: String { t("好", "好", "OK") }
  public var settingsTitle: String { t("設定", "设置", "Settings") }

  // MARK: - Top HUD

  public var engineOfflinePill: String { t("離線 0.8B", "离线 0.8B", "Offline 0.8B") }
  public var engineSparkPill: String { t("Spark 35B", "Spark 35B", "Spark 35B") }
  public var modeNormalShort: String { t("單句", "单句", "Normal") }
  public var modeContinuousShort: String { t("連續", "连续", "Live") }
  public var modeNormalFull: String { t("普通模式（單句保護）", "普通模式（单句保护）", "Normal (One-by-One)") }
  public var modeContinuousFull: String { t("連續模式（即時對話）", "连续模式（实时对话）", "Live Continuous") }
  public var openSettingsA11y: String { t("開啟設定", "打开设置", "Open settings") }
  public var openToolsA11y: String { t("開啟工具選單", "打开工具菜单", "Open tools menu") }
  public var resetViewTitle: String { t("重設視角", "重置视角", "Reset") }

  public func switchAvatarA11y(_ current: String, next: String) -> String {
    t("手語員：\(current)，點一下切換至 \(next)", "手语员：\(current)，轻点切换至 \(next)", "Signer \(current), tap to switch to \(next)")
  }

  public func sessionModeA11y(_ mode: SigningSessionMode) -> String {
    switch mode {
    case .normal:
      return t("普通模式：逐句安全播放，唔會突然打斷目前手語", "普通模式：逐句安全播放，不会突然打断当前手语", "Normal mode: plays one sign at a time without interrupting active playback")
    case .continuous:
      return t("連續模式：持續聆聽並自動順序接續播放 3D 手語", "连续模式：持续聆听并自动顺序接续播放 3D 手语", "Live continuous mode: keeps listening and chains 3D signs smoothly")
    }
  }

  // MARK: - Stage, Caption, Live Transcript & Queue

  public var stageWelcomePrimary: String {
    t("輸入、講出或影相掃描文字，即刻 3D 手語", "输入、说出或拍照扫描文字，即时 3D 手语", "Type, speak, or scan text to sign in 3D")
  }
  public var stageWelcomeSubtitleNormal: String {
    t("新句子會依次排隊播放", "新句子会依次排队播放", "Each phrase plays in order")
  }
  public var stageWelcomeSubtitleContinuous: String {
    t("點一下咪高峰開始連續對話", "轻点麦克风开始连续对话", "Tap the mic to start a live conversation")
  }
  public var signingStatus: String { t("正在生成手語…", "正在生成手语…", "Signing…") }
  public var nowSigningLabel: String { t("正在打手語", "正在打手语", "Now Signing") }
  public var upNextLabel: String { t("下一句", "下一句", "Up Next") }
  public var liveListeningLabel: String { t("即時聆聽中", "实时聆听中", "Live Listening") }
  public var normalListeningLabel: String { t("單句聆聽中…", "单句聆听中…", "Listening…") }
  public var tapStopWhenDone: String { t("講完自動停，或點停止", "说完自动停，或点停止", "Stops automatically, or tap Stop") }
  public var continuousListeningHint: String { t("停頓時自動加入佇列", "停顿时自动加入队列", "Pause to queue a phrase") }
  public var expandCaptionA11y: String { t("放大全螢幕字幕", "放大全屏字幕", "Expand fullscreen caption") }
  public var flippedCaptionHint: String { t("已旋轉 180°，方便對面閱讀", "已旋转 180°，方便对面阅读", "Flipped 180° for across the table") }
  public var uprightCaptionHint: String { t("可將電話面向對方閱讀", "可将手机面向对方阅读", "Turn phone toward the reader") }

  public func queuedBadgeText(count: Int) -> String {
    t("排隊 +\(count)", "排队 +\(count)", "+\(count) queued")
  }

  public func playingWithQueueStatus(count: Int) -> String {
    t("播放中 · \(count) 句排隊", "播放中 · \(count) 句排队", "Playing · \(count) queued")
  }

  public func queuedConfirmationBanner(_ phrase: String, count: Int) -> String {
    let snippet = phrase.count > 16 ? String(phrase.prefix(16)) + "…" : phrase
    return t(
      "已安全排隊（第 \(count) 位）：「\(snippet)」",
      "已安全排队（第 \(count) 位）：“\(snippet)”",
      "Queued safely (#\(count)): “\(snippet)”"
    )
  }

  public var queueSheetTitle: String { t("手語播放佇列", "手语播放队列", "Signing Queue") }
  public var queueEmptyTitle: String { t("目前冇排隊句子", "目前没有排队句子", "No queued phrases") }
  public var queueEmptySubtitle: String {
    t("正在播放手語時收到新訊息，會自動安全排喺度，唔會突然打斷。", "正在播放手语时收到新消息，会自动安全排在这里，不会突然打断。", "New messages arriving during playback queue here calmly instead of interrupting.")
  }
  public var skipButton: String { t("下一句", "下一句", "Skip") }
  public var replayButton: String { t("重播", "重播", "Replay") }
  public var clearQueueButton: String { t("清空佇列", "清空队列", "Clear Queue") }
  public var pauseA11y: String { t("暫停", "暂停", "Pause") }
  public var playA11y: String { t("播放", "播放", "Play") }
  public var exportA11y: String { t("匯出或分享手語", "导出或分享手语", "Export or share sign") }
  public var removeItemA11y: String { t("從佇列移除", "从队列移除", "Remove from queue") }

  public func speedDescriptor(_ speed: PlaybackSpeed) -> String {
    switch speed {
    case .slow: return t("慢速", "慢速", "Slow")
    case .calm: return t("舒緩", "舒缓", "Calm")
    case .normal: return t("標準", "标准", "Normal")
    }
  }

  public func speedA11y(_ speed: PlaybackSpeed) -> String {
    t("手語速度 \(speed.label)（\(speedDescriptor(speed))）", "手语速度 \(speed.label)（\(speedDescriptor(speed))）", "Signing speed \(speed.label) (\(speedDescriptor(speed)))")
  }

  // MARK: - Composer & Quick Chips

  public var composerPlaceholderNormal: String {
    t("輸入訊息", "输入消息", "Type a message")
  }
  public var composerPlaceholderContinuous: String {
    t("輸入下一句", "输入下一句", "Next phrase")
  }
  public var sendPhraseA11y: String { t("送出並打手語", "发送并打手语", "Send to sign") }
  public var startMicNormalA11y: String { t("開始單句語音輸入", "开始单句语音输入", "Start single-utterance voice input") }
  public var startMicContinuousA11y: String { t("開始連續即時語音手語", "开始连续实时语音手语", "Start live continuous voice signing") }
  public var stopMicA11y: String { t("停止語音輸入", "停止语音输入", "Stop voice input") }
  public var openDocButtonA11y: String { t("文件與 PDF 翻譯", "文档与 PDF 翻译", "Translate Document or PDF") }

  public var quickPhrases: [(title: String, phrase: String, lang: SignLanguage, script: WrittenScript)] {
    switch language {
    case .zhHant:
      return [
        ("食咗飯未", "食咗飯未", .hksl, .zhHantHK),
        ("唔使等我", "唔使等我", .hksl, .zhHantHK),
        ("飲水", "飲水", .hksl, .zhHantHK),
        ("多謝你", "多謝你", .hksl, .zhHantHK),
        ("我今日仲未食午飯", "我今日仲未食午飯", .hksl, .zhHantHK),
      ]
    case .zhHans:
      return [
        ("吃饭了吗", "吃饭了吗", .hksl, .zhHans),
        ("不用等我", "不用等我", .hksl, .zhHans),
        ("喝水", "喝水", .hksl, .zhHans),
        ("谢谢你", "谢谢你", .hksl, .zhHans),
        ("请慢一点", "请慢一点", .hksl, .zhHans),
      ]
    case .en:
      return [
        ("Hello", "Hello", .hksl, .en),
        ("Drink water", "Drink water", .hksl, .en),
        ("Have you eaten?", "Have you eaten?", .hksl, .en),
        ("Thank you", "Thank you", .hksl, .en),
        ("No need to wait", "No need to wait", .hksl, .en),
      ]
    }
  }

  // MARK: - Camera / Photo OCR (VisionTextScanner)

  public var scanTextTitle: String { t("掃描相片文字", "扫描照片文字", "Scan Text") }
  public var scanOnDeviceSection: String { t("於本機離線辨識（保護私隱）", "在本机离线识别（保护隐私）", "On-Device Private OCR") }
  public var scanSendToSparkMenu: String { t("辨識後傳送到 Spark 35B", "识别后发送到 Spark 35B", "Send scanned text to Spark 35B") }
  public var choosePhoto: String { t("從相簿揀相", "从相册选择照片", "Choose Photo") }
  public var takePhoto: String { t("即刻影相掃描", "拍照扫描文字", "Take Photo") }
  public var scanCameraPermissionDenied: String {
    t("請喺「設定」開啟相機權限先可以影相掃描。", "请在“设置”中开启相机权限后拍照扫描。", "Please allow Camera access in Settings to scan text.")
  }
  public var scanLowConfidenceBanner: String {
    t("睇唔清部分文字，請核對或靠近再影。", "部分文字不够清晰，请核对或靠近重拍。", "Some text looks unclear — please check or retake the photo.")
  }
  public var scanNeedOfflineBundleBanner: String {
    t("已成功讀取文字。請安裝離線 0.8B 模型包或切換至 Spark 35B 播放 3D 手語。", "已成功读取文字。请安装离线 0.8B 模型包或切换至 Spark 35B 播放 3D 手语。", "Text scanned. Install the offline 0.8B bundle or switch to Spark 35B to sign in 3D.")
  }
  public var scanAndSignSubtitle: String { t("影相或揀相，離線讀取文字即刻打手語", "拍照或选图，离线读取文字即时打手语", "Scan a photo offline and sign immediately") }

  // MARK: - Safety & Human Interpreter Warmth

  public var criticalDetailsFootnote: String {
    t("重要醫療／金額／日期請以文字核對，必要時聯絡註冊手語傳譯員", "重要医疗／金额／日期请以文字核对，必要时联系注册手语传译员", "Verify critical medical, financial, or legal details in writing or with an interpreter")
  }
  public var interpreterReminderTitle: String {
    t("安心溝通與傳譯提醒", "安心沟通与传译提醒", "Trust & Human Interpreter Guidance")
  }
  public var interpreterReminderBody: String {
    t("OpenDeaf 專為日常家庭與生活溝通設計，並於本機優先保障私隱。如涉及醫療處方、法律文件、財務簽署或緊急求助，請同時以書面確認並聯絡合資格註冊手語傳譯員。",
      "OpenDeaf 专为日常家庭与生活沟通设计，并在本机优先保障隐私。涉及医疗处方、法律文件、财务签署或紧急求助时，请同时书面确认并联系合资格注册手语传译员。",
      "OpenDeaf is designed for calm everyday communication with on-device privacy first. For medical dosages, legal notices, financial agreements, or emergencies, always verify in writing and consult a qualified human sign language interpreter.")
  }
  public var strictGuardrailTitle: String { t("嚴格高風險攔截", "严格高风险拦截", "Strict Safety Guardrail") }
  public var strictGuardrailOnDesc: String {
    t("遇見醫療、劑量、金額或法律字眼時暫停 3D 手語，改為清晰大字字幕。", "遇到医疗、剂量、金额或法律字眼时暂停 3D 手语，改为清晰大字字幕。", "Pauses 3D signing on medical, dosage, financial, or legal phrases (caption only).")
  }
  public var strictGuardrailOffDesc: String {
    t("預設關閉 — 順暢播放任何句子，並在重要資料下顯示溫和文字核對提示。", "默认关闭 — 顺畅播放任意句子，并在重要信息下方显示温和文字核对提示。", "Off by default — signs smoothly in 3D with a quiet written-check note for critical details.")
  }
  public var strictGuardrailBannerSub: String {
    t("高風險內容目前以大字字幕顯示，保障理解準確", "高风险内容目前以大字字幕显示，保障理解准确", "Caption-only mode active for high-stakes details")
  }

  // MARK: - Settings Sheet

  public var languageSectionTitle: String { t("介面語言與語音", "界面语言与语音", "Language & Speech") }
  public var appLanguageLabel: String { t("介面語言", "界面语言", "App Language") }
  public var speechInputLanguageLabel: String { t("語音辨識語言", "语音识别语言", "Speech Input Language") }
  public var speechInputHint: String {
    t("語音只在 iPhone 上辨識，需安裝相應語言。", "语音仅在 iPhone 上识别，需安装相应语言。", "Speech stays on this iPhone. The selected language must be available offline.")
  }
  public func spokenLanguageShort(_ lang: SpokenLanguage) -> String {
    switch lang {
    case .yue: return t("粵語 (香港)", "粤语 (香港)", "Cantonese")
    case .zh: return t("普通話", "普通话", "Mandarin")
    case .en: return "English"
    }
  }
  public func spokenLanguageSubtitle(_ lang: SpokenLanguage) -> String {
    lang.localeTag
  }

  public var signingPlaybackSectionTitle: String { t("手語模式與速度", "手语模式与速度", "Signing Mode & Speed") }
  public var defaultModeLabel: String { t("會話模式", "会话模式", "Session Mode") }
  public var normalModeDesc: String {
    t("每次收音一句。新句子會等目前的手語播完。", "每次收音一句。新句子会等当前手语播完。", "The mic stops after one phrase. New phrases wait their turn.")
  }
  public var continuousModeDesc: String {
    t("持續聆聽。每次停頓或送出文字時都會加入佇列。", "持续聆听。每次停顿或发送文字时都会加入队列。", "The mic stays on. Pauses and typed messages add phrases to the queue.")
  }
  public var signingSpeedLabel: String { t("手語播放速度", "手语播放速度", "Signing Speed") }

  public var onDeviceSectionTitle: String { t("離線 0.8B 引擎", "离线 0.8B 引擎", "On-Device 0.8B") }
  public var preferOnDeviceTitle: String { t("優先使用本機離線模型", "优先使用本机离线模型", "Prefer On-Device Offline") }
  public var preferOnDeviceDesc: String {
    t("100% 喺 iPhone 本機透過 Apple Neural Engine 運算，毋須上網。", "100% 在 iPhone 本机通过 Apple Neural Engine 运行，无需联网。", "Run 100% locally on Apple Neural Engine with zero network requests.")
  }
  public var scanBundles: String { t("掃描模型包", "扫描模型包", "Scan Bundles") }
  public var loadCoreML: String { t("載入 ANE", "加载 ANE", "Load ANE") }
  public var reloadCoreML: String { t("重新載入 ANE", "重新加载 ANE", "Reload ANE") }
  public var loadingEllipsis: String { t("載入中…", "加载中…", "Loading…") }
  public var bundleNotInstalled: String { t("未安裝", "未安装", "Not Installed") }
  public var bundleScanning: String { t("掃描中…", "扫描中…", "Scanning…") }
  public var bundleInvalid: String { t("校驗失敗", "校验失败", "Invalid") }
  public var bundlePlaceHint: String {
    t("將 `.opendeaf` 模型包放入「檔案 → OpenDeaf/Bundles」，然後點按「掃描模型包」。", "将 `.opendeaf` 模型包放入“文件 → OpenDeaf/Bundles”，然后轻点“扫描模型包”。", "Place an `.opendeaf` bundle in Files → OpenDeaf/Bundles, then tap Scan Bundles.")
  }

  public var sparkBridgeSectionTitle: String { t("Spark 35B Pro 橋接", "Spark 35B Pro 桥接", "Spark 35B Pro Bridge") }
  public var statusConnected: String { t("已連線", "已连接", "Connected") }
  public var statusWarming: String { t("預熱中", "预热中", "Warming") }
  public var statusOffline: String { t("離線", "离线", "Offline") }

  public var signLanguageLabel: String { t("目標手語", "目标手语", "Sign Language") }
  public var writtenScriptLabel: String { t("字幕書寫文字", "字幕书写文字", "Written Script") }
  public var digitalSignerLabel: String { t("3D 手語員", "3D 手语员", "3D Digital Signer") }
  public var studioLightModeTitle: String { t("淺色日光模式", "浅色日光模式", "Studio Light Mode") }
  public var studioLightModeDesc: String {
    t("柔和淺灰畫布，適合日間光線充足環境與低視力閱讀", "柔和浅灰画布，适合日间光线充足环境与低视力阅读", "Warm alabaster canvas for bright rooms and high readability")
  }
  public var importCustomVRM: String { t("匯入自訂 .vrm 手語員", "导入自定义 .vrm 手语员", "Import Custom .vrm Avatar") }
  public var resetCustomVRMHint: String {
    t("於設定重設自訂模型後，即可切換內置手語員 Sam / Amy。", "在设置中重置自定义模型后，即可切换内置手语员 Sam / Amy。", "Reset the custom avatar in Settings to use Sam or Amy.")
  }

  public var developerLabTitle: String { t("開發者實驗室", "开发者实验室", "Developer Lab") }
  public var developerLabSubtitle: String {
    t("55 骨骼手指檢驗 · 核驗回執 · 橋接狀態", "55 骨骼手指检验 · 核验回执 · 桥接状态", "55-Bone Finger Lab · Verification receipts · Bridge metrics")
  }

  // MARK: - Model Picker & Tools Drawer

  public var modelPickerTitle: String { t("模型與手語引擎", "模型与手语引擎", "Model & Engine") }
  public var onDeviceBadge: String { t("本機離線", "本机离线", "On-Device") }
  public var onDeviceSubtitle: String { t("離線 · 即時 · 私密", "离线 · 即时 · 私密", "Offline · Instant · Private") }
  public var sparkProBadge: String { "Spark Pro" }
  public var sparkProSubtitle: String { t("旗艦模型 · 區域網橋接", "旗舰模型 · 局域网桥接", "Flagship · Live Bridge") }
  public var translateDocTitle: String { t("文件 / PDF 手語翻譯", "文档 / PDF 手语翻译", "Translate Document / PDF") }
  public var translateDocSubtitle: String { t("PDF、DOCX、通告或貼上文字", "PDF、DOCX、通知或粘贴文字", "PDF, DOCX, or pasted notices") }
  public var cameraCaptureTitle: String { t("相機手語錄製", "相机手语录制", "Camera Sign Capture") }
  public var cameraCaptureSubtitle: String { t("對鏡頭打手語 → 文字與語音", "对镜头打手语 → 文字与语音", "Sign to camera → text & speech") }
  public var savedPhrasesTitle: String { t("家庭常用手語庫", "家庭常用手语库", "Saved Phrases & Studio") }
  public var clearStageTitle: String { t("清空目前舞台", "清空当前舞台", "Clear Stage") }
  public var appearanceTitle: String { t("外觀主題", "外观主题", "Appearance") }
  public var lightLabel: String { t("淺色", "浅色", "Light") }
  public var darkLabel: String { t("深色", "深色", "Dark") }
  public var appearanceLightDesc: String { t("柔和日光工作室", "柔和日光工作室", "Warm Studio Light") }
  public var appearanceDarkDesc: String { t("深邃曜石工作室", "深邃曜石工作室", "Obsidian Studio Dark") }

  public func savedPhrasesSubtitle(count: Int) -> String {
    if count == 0 {
      return t("錄製專屬家庭手語", "录制专属家庭手语", "Record private family home signs")
    }
    return t("已儲存 \(count) 個家庭手語", "已保存 \(count) 个家庭手语", "\(count) private family signs")
  }

  // MARK: - Document Translator Sheet

  public var docNavTitle: String { t("文件翻譯", "文档翻译", "Document Translator") }
  public var docTabPaste: String { t("貼上文字", "粘贴文字", "Paste Text") }
  public var docTabUpload: String { t("上載檔案", "上传文件", "Upload File") }
  public var docHeaderTitle: String { t("政府通告 · 醫療單張 · 通知書", "政府通知 · 医疗单张 · 公告", "Civic Notices · Medical Leaflets · News") }
  public var docHeaderSubtitle: String {
    t("支援 PDF、DOCX、TXT、MD、HTML · 精確保留數字日期與六態否定語義", "支持 PDF、DOCX、TXT、MD、HTML · 精确保留数字日期与六态否定语义", "Supports PDF, DOCX, TXT, MD, HTML · Preserves exact numbers, dates & negation")
  }
  public var docOfflineTitle: String { t("目前為離線 0.8B 模式", "当前为离线 0.8B 模式", "On-Device Offline Mode Active") }
  public var docOfflineWithBundle: String {
    t("整份 PDF/DOCX 核驗需要連接 Spark 橋接；您亦可用上方「掃描相片文字」或返回主舞台直接以本機 0.8B 離線打手語。", "整份 PDF/DOCX 核验需要连接 Spark 桥接；您也可以用上方“扫描照片文字”或返回主舞台直接用本机 0.8B 离线打手语。", "Full PDF/DOCX document parsing requires Spark Bridge. You can still scan a photo above or sign directly on-device on the main stage.")
  }
  public var docOfflineNoBundle: String {
    t("翻譯文件需在設定選擇 Spark 35B。你亦可在本機掃描相片文字。", "翻译文件需在设置选择 Spark 35B。你也可以在本机扫描照片文字。", "Select Spark 35B in Settings to translate documents. You can still scan photos on this device.")
  }
  public var docSourceTextLabel: String { t("文件原文", "文档原文", "Source Text") }
  public var docPastePlaceholder: String {
    t("貼上政府通告、醫院覆診信、新聞或任何文字內容…", "粘贴政府通知、医院复诊信、新闻或任意文字内容…", "Paste a civic notice, hospital appointment letter, or article…")
  }
  public var docChooseFileLabel: String { t("選擇檔案（≤ 10 MB）", "选择文件（≤ 10 MB）", "Choose File (≤ 10 MB)") }
  public var docChooseFilePlaceholder: String { t("選擇 PDF / DOCX / TXT / MD / HTML 檔案", "选择 PDF / DOCX / TXT / MD / HTML 文件", "Select a PDF, DOCX, TXT, MD, or HTML file") }
  public var docChooseFileHint: String { t("點一下瀏覽「檔案」App", "轻点浏览“文件”App", "Tap to browse Files") }
  public var docDomainLabel: String { t("文件類別", "文档类别", "Document Type") }
  public var docStrictTitle: String { t("嚴格政務／高風險核驗", "严格政务／高风险核验", "Strict Civic / High-Stakes Check") }
  public var docStrictDesc: String {
    t("啟用雙語核驗與歧義攔截，檢查重要數值與否定語意", "启用双语核验与歧义拦截，检查重要数值和否定语义", "Check numbers and negations and hold ambiguous passages for review.")
  }
  public var docTranslating: String { t("正在解析與核驗…", "正在解析与核验…", "Analyzing & verifying…") }
  public var docTranslateButtonPaste: String { t("翻譯為結構化手語計劃", "翻译为结构化手语计划", "Translate to Sign Plan") }
  public var docTranslateButtonUpload: String { t("上載並翻譯文件", "上传并翻译文档", "Upload & Translate") }
  public var docPlayClauseButton: String { t("用 3D 手語播放", "用 3D 手语播放", "Sign in 3D") }
  public var docBlockedClauseButton: String { t("已攔截 · 請閱讀文字原文", "已拦截 · 请阅读文字原文", "Held · Read text only") }
  public var docHighStakesAbstainTitle: String { t("高風險內容已暫停手語輸出", "高风险内容已暂停手语输出", "High-Stakes Content Held (Caption Only)") }
  public var docHighStakesNoticeTitle: String { t("重要醫療／政務／法律提醒", "重要医疗／政务／法律提醒", "Important Civic / Medical / Legal Notice") }
  public var docPiiBannerTitle: String { t("已自動遮蔽私隱資料", "已自动遮蔽隐私信息", "Privacy Protection Active") }

  public func docDomainTitle(_ domain: DocDomain) -> String {
    switch domain {
    case .general: return t("一般", "一般", "General")
    case .civic: return t("政務", "政务", "Civic")
    case .medical: return t("醫療", "医疗", "Medical")
    case .legal: return t("法律", "法律", "Legal")
    case .news: return t("新聞", "新闻", "News")
    }
  }

  public func docClausesHeading(count: Int) -> String {
    t("分段手語計劃（\(count) 句）", "分段手语计划（\(count) 句）", "Sign Plan (\(count) Clauses)")
  }

  public func docPiiDetail(count: Int) -> String {
    t("已偵測並遮蔽 \(count) 處個人資料（例如身份證或電話號碼）。", "已检测并遮蔽 \(count) 处个人资料（例如身份证或电话号码）。", "Detected and redacted \(count) personal detail(s) before processing.")
  }

  public func clauseStatus(_ status: ClauseStatus6) -> String {
    switch status {
    case .asserted: t("肯定", "肯定", "Affirmed")
    case .negated: t("否定", "否定", "Negated")
    case .notYet: t("尚未", "尚未", "Not yet")
    case .prohibited: t("禁止", "禁止", "Prohibited")
    case .notRequired: t("毋須", "无需", "Not required")
    case .unspecified: t("未確定", "未确定", "Unclear")
    }
  }

  public func quantityLabel(_ kind: String) -> String {
    switch kind {
    case "currency": t("金額", "金额", "Money")
    case "date": t("日期", "日期", "Date")
    case "time": t("時間", "时间", "Time")
    case "dosage": t("劑量", "剂量", "Dosage")
    case "percentage": t("百分比", "百分比", "Percent")
    case "phone_hotline": t("熱線", "热线", "Hotline")
    case "statutory_ref": t("條例", "条例", "Statute")
    case "range": t("範圍", "范围", "Range")
    case "inequality": t("上限／下限", "上限／下限", "Limit")
    case "fraction": t("分數", "分数", "Fraction")
    case "identifier": t("編號", "编号", "ID")
    default: t("數值", "数值", "Value")
    }
  }

  func cues(_ controls: HKSLNMMControlsV2) -> [String] {
    var cues = [String]()
    if controls.negBackwardTilt { cues.append(t("後仰否定", "后仰否定", "Tilt back for negation")) }
    if controls.useHeadshake && controls.signLanguage.lowercased() != "hksl" {
      cues.append(t("搖頭否定", "摇头否定", "Shake head for negation"))
    }
    if controls.polarBrowRaise { cues.append(t("是非問揚眉", "是非问扬眉", "Raise brows for yes/no question")) }
    if controls.whBrowRaiseGaze { cues.append(t("疑問揚眉注視", "疑问扬眉注视", "Raise brows and hold gaze")) }
    if controls.conditionalBrowForward { cues.append(t("條件前傾", "条件前倾", "Lean forward for condition")) }
    if controls.topicBrowRaise { cues.append(t("話題揚眉", "话题扬眉", "Raise brows for topic")) }
    if let role = controls.roleShiftTarget, !role.isEmpty {
      cues.append(t("角色轉換", "角色转换", "Role shift") + " " + role)
    }
    return cues
  }

  func documentError(_ error: Error) -> String {
    switch error as? DocTranslateError {
    case .invalidServerURL: errInvalidURL
    case .emptyInput: t("請輸入文字或選擇檔案。", "请输入文字或选择文件。", "Enter text or choose a file.")
    case .unsupportedFileFormat: t("不支援此檔案格式。", "不支持此文件格式。", "Unsupported file format.")
    case .fileTooLarge: t("請選擇不超過 10 MB 的檔案。", "请选择不超过 10 MB 的文件。", "Choose a file up to 10 MB.")
    case .serverError(let code, _): t("文件服務錯誤", "文档服务错误", "Document service error") + " (HTTP \(code))"
    case nil: t("無法讀取文件，請檢查檔案及連線。", "无法读取文档，请检查文件及连接。", "Couldn’t read the document. Check the file and connection.")
    }
  }

  func fixtureName(_ fixture: DiagnosticFixture3D) -> String {
    switch fixture {
    case .openHands: t("張開雙手", "张开双手", "Open hands")
    case .indexPip100: t("食指彎曲 100°", "食指弯曲 100°", "100° index bend")
    case .thumbIndexPinch: t("拇指食指捏合", "拇指食指捏合", "Finger pinch")
    case .palmTurnover: t("翻掌", "翻掌", "Palm turnover")
    }
  }

  // MARK: - Friendly Error Messages

  public var errSparkCantSign: String { t("Spark 暫時未能生成呢句手語。", "Spark 暂时未能生成这句手语。", "Spark couldn’t sign this phrase right now.") }
  public var errStreamInterrupted: String { t("3D 串流中斷 — 點一下重播或切換至離線 0.8B。", "3D 串流中断 — 轻点重播或切换至离线 0.8B。", "3D stream interrupted — tap Replay or switch to Offline 0.8B.") }
  public var errStreamOutOfSync: String { t("動作資料不同步 — 請點一下重播再試。", "动作数据不同步 — 请轻点重播重试。", "Motion stream out of sync — tap Replay to retry.") }
  public var errConnectionLost: String { t("網絡中斷 — 可切換至離線 0.8B 或重試。", "网络中断 — 可切换至离线 0.8B 或重试。", "Connection lost — switch to Offline 0.8B or retry.") }
  public var errTimedOut: String { t("Spark 回應逾時，請再試。", "Spark 响应超时，请重试。", "Spark took too long to respond.") }
  public var errCantReachSpark: String { t("未能連接 Spark 伺服器 — 請於設定檢查網址。", "未能连接 Spark 服务器 — 请在设置中检查地址。", "Couldn’t reach Spark server — check the URL in Settings.") }
  public var errNetworkHiccup: String { t("網絡暫時唔穩定 — 請點一下重播再試。", "网络暂时不稳定 — 请轻点重播重试。", "Network hiccup — tap Replay to try again.") }
  public var errGenericSign: String { t("暫未能完成 3D 手語 — 請重播或切換至離線 0.8B。", "暂未能完成 3D 手语 — 请重播或切换至离线 0.8B。", "Couldn’t complete 3D signing — tap Replay or switch to Offline 0.8B.") }
  public var errSparkOfflineFallback: String { t("Spark 未連線 — 可切換至離線 0.8B 或喺設定檢查連線。", "Spark 未连接 — 可切换至离线 0.8B 或在设置中检查连接。", "Spark offline — switch to Offline 0.8B or check connection in Settings.") }
  public var errInvalidURL: String { t("請輸入有效嘅 HTTP 或 HTTPS 伺服器網址。", "请输入有效的 HTTP 或 HTTPS 服务器地址。", "Enter a valid HTTP or HTTPS server address.") }
  public var storageError: String { t("未能讀寫家庭手語庫。", "无法读写家庭手语库。", "Unable to access saved signs.") }
  public var noPose: String { t("未能擷取動作，請再試。", "未能捕捉动作，请重试。", "No movement captured. Try again.") }
  public var longCapture: String { t("片段太長，請分段錄製。", "片段过长，请分段录制。", "The recording is too long. Try a shorter clip.") }
  public var importFailed: String { t("無法匯入手語員。", "无法导入手语员。", "Couldn’t import this signer.") }
  public var reviewCapture: String { t("請先核對辨識結果。", "请先核对识别结果。", "Review the recognized text first.") }
  public var errOfflineSign: String { t("未能生成手語，請檢查離線模型包。", "未能生成手语，请检查离线模型包。", "Couldn’t sign this phrase. Check the offline model bundle.") }
  public var errMicUnavailable: String { t("未能收音。請檢查咪高峰、語音辨識權限及離線語言。", "无法收音。请检查麦克风、语音识别权限和离线语言。", "Mic unavailable. Check microphone and speech access and the offline language.") }
}
