import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  buildMultimodalFormData,
  buildOfflineCapabilities,
  detectModalityFromFile,
  detectModalityFromFilename,
  fetchMultimodalCapabilities,
  formatTimeRange,
  formatTimestamp,
  normalizeMultimodalCapabilities,
  normalizeMultimodalTranslateResponse,
  parseSubtitles,
  summarizeSixPointVerification,
  translateMultimodalFile,
  type DocVerificationReport,
  type MultimodalTimelineSegment,
} from "../src/multimodal";
import {
  CapabilityStrip,
  MultimodalWorkbench,
  SixPointVerificationPanel,
  SubtitleTimelineRail,
} from "../src/MultimodalWorkbench";

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("Multimodal file & modality detection", () => {
  it.each([
    ["notice.pdf", "application/pdf", "document"],
    ["briefing.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document", "document"],
    ["policy.html", "text/html", "document"],
    ["notes.md", "text/markdown", "document"],
    ["plain.txt", "text/plain", "document"],
    ["poster.png", "image/png", "image"],
    ["letter.jpg", "image/jpeg", "image"],
    ["scan.jpeg", "image/jpeg", "image"],
    ["signage.webp", "image/webp", "image"],
    ["broadcast.srt", "application/x-subrip", "subtitles"],
    ["captions.vtt", "text/vtt", "subtitles"],
    ["voicemail.mp3", "audio/mpeg", "audio_video"],
    ["clinic.wav", "audio/wav", "audio_video"],
    ["memo.m4a", "audio/mp4", "audio_video"],
    ["briefing.mp4", "video/mp4", "audio_video"],
    ["clip.mov", "video/quicktime", "audio_video"],
  ] as const)("detects %s (%s) as %s", (name, type, expected) => {
    expect(detectModalityFromFilename(name, type)).toBe(expected);
    expect(detectModalityFromFile({ name, type })).toBe(expected);
  });

  it("falls back to MIME type when extension is omitted and rejects unsupported types", () => {
    expect(detectModalityFromFilename("camera-upload", "image/webp")).toBe("image");
    expect(detectModalityFromFilename("recording", "audio/wav")).toBe("audio_video");
    expect(detectModalityFromFilename("archive.zip", "application/zip")).toBeNull();
  });
});

describe("Client-side zero-dep SRT / WebVTT subtitle parser", () => {
  it("parses Cantonese and English SRT cues with CRLF, BOM, and comma timestamps", () => {
    const raw =
      "\uFEFF1\r\n00:00:00,000 --> 00:00:03,200\r\n食飯\r\n\r\n2\r\n00:00:03,250 --> 00:00:07,500\r\n請於星期五到達專科門診。\r\n查詢請致電 1823。\r\n";
    const parsed = parseSubtitles(raw, "clinic.srt");
    expect(parsed.format).toBe("srt");
    expect(parsed.cues).toHaveLength(2);
    expect(parsed.cues[0]).toMatchObject({
      index: 1,
      start_s: 0,
      end_s: 3.2,
      text: "食飯",
    });
    expect(parsed.cues[1]).toMatchObject({
      index: 2,
      start_s: 3.25,
      end_s: 7.5,
      text: "請於星期五到達專科門診。 查詢請致電 1823。",
    });
    expect(formatTimestamp(3.2)).toBe("00:03.2");
    expect(formatTimeRange(0, 3.2)).toBe("00:00.0 → 00:03.2");
    expect(formatTimestamp(3661.4)).toBe("01:01:01.4");
  });

  it("parses WebVTT ignoring header, NOTE, STYLE, cue settings, and inline tags", () => {
    const vtt = [
      "WEBVTT",
      "",
      "NOTE Internal broadcast metadata",
      "",
      "STYLE",
      "::cue { color: white; }",
      "",
      "00:01.500 --> 00:04.750 align:start position:0%",
      "<v Host><i>長者津貼</i> &amp; 交通消息</v>",
      "",
      "00:05.000 --> 00:08.000",
      "今日天氣幾好。",
    ].join("\n");

    const parsed = parseSubtitles(vtt, "news.vtt");
    expect(parsed.format).toBe("vtt");
    expect(parsed.cues).toHaveLength(2);
    expect(parsed.cues[0]).toMatchObject({
      start_s: 1.5,
      end_s: 4.75,
      text: "長者津貼 & 交通消息",
    });
    expect(parsed.cues[1]).toMatchObject({
      start_s: 5,
      end_s: 8,
      text: "今日天氣幾好。",
    });
  });
});

describe("Capabilities API normalization & fallback behavior", () => {
  it("normalizes live doc_api.py /api/v3/multimodal/capabilities payload honestly", async () => {
    const fetchMock = vi.fn().mockResolvedValueOnce(
      Response.json({
        supported_formats: ["txt", "md", "html", "docx", "pdf", "srt", "vtt", "png", "mp4"],
        available_formats: ["txt", "md", "html", "docx", "pdf", "srt", "vtt", "png"],
        modalities: {
          document: true,
          subtitles: true,
          image: true,
          scanned_pdf: false,
          audio: false,
          video: false,
        },
        backends: {
          ocr: ["tesseract"],
          asr: [],
          vlm_endpoint: "blocked_by_privacy",
          asr_endpoint: "unset",
          ffmpeg: true,
          pillow: true,
          pdfium: false,
        },
      }),
    );
    vi.stubGlobal("fetch", fetchMock);

    const caps = await fetchMultimodalCapabilities();
    expect(fetchMock).toHaveBeenCalledWith("/api/v3/multimodal/capabilities", {
      signal: undefined,
    });
    expect(caps.source).toBe("multimodal_api");
    expect(caps.modalities.text.available).toBe(true);
    expect(caps.modalities.document.available).toBe(true);
    expect(caps.modalities.subtitles.available).toBe(true);
    expect(caps.modalities.image_ocr_or_vlm).toMatchObject({
      available: true,
      mode: "live",
      backend: "tesseract",
    });
    expect(caps.modalities.audio_video_asr).toMatchObject({
      available: false,
      mode: "unconfigured",
    });
    expect(caps.modalities.audio_video_asr.hint).toBeTruthy();
  });

  it("falls back cleanly to /api/v3/doc/health when multimodal endpoint returns 404", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(new Response("Not Found", { status: 404 }))
      .mockResolvedValueOnce(
        Response.json({
          status: "ok",
          package: "opendeaf_doc_translator",
          supported_formats: ["txt", "md", "html", "docx", "pdf"],
          license_firewall: "apache-2.0-clean-room",
        }),
      );
    vi.stubGlobal("fetch", fetchMock);

    const caps = await fetchMultimodalCapabilities();
    expect(caps.source).toBe("doc_health_fallback");
    expect(caps.bridgeOnline).toBe(true);
    expect(caps.deploymentMode).toBe("Private on-premise");
    expect(caps.modalities.document.available).toBe(true);
    expect(caps.modalities.subtitles.mode).toBe("client_preview");
    expect(caps.modalities.image_ocr_or_vlm.available).toBe(false);
    expect(caps.modalities.audio_video_asr.available).toBe(false);
  });

  it("reports offline capabilities honestly while preserving client-side SRT/VTT preview", async () => {
    const fetchMock = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"));
    vi.stubGlobal("fetch", fetchMock);

    const caps = await fetchMultimodalCapabilities();
    expect(caps.source).toBe("offline");
    expect(caps.bridgeOnline).toBe(false);
    expect(caps.modalities.subtitles.available).toBe(true);
    expect(caps.modalities.subtitles.mode).toBe("client_preview");
    expect(caps.modalities.image_ocr_or_vlm.available).toBe(false);
    expect(caps.modalities.audio_video_asr.available).toBe(false);
  });

  it("normalizes explicit modality keys and sanitizes legacy backend strings", () => {
    const caps = normalizeMultimodalCapabilities({
      deployment_mode: "apache-2.0-clean-room",
      modalities: {
        text: { available: true, backend: "opendeaf-tier2" },
        document: { available: true, backend: "pdf-docx" },
        subtitles: { available: true, backend: "srt-vtt" },
        image_ocr_or_vlm: { available: true, backend: "local-vlm" },
        audio_video_asr: { available: false, hint: "Configure local Whisper ASR." },
      },
    });
    expect(caps.deploymentMode).toBe("Private on-premise");
    expect(caps.modalities.image_ocr_or_vlm.backend).toBe("local-vlm");
    expect(caps.modalities.audio_video_asr.available).toBe(false);
    expect(caps.modalities.audio_video_asr.hint).toBe("Configure local Whisper ASR.");
  });
});

describe("Image, media, subtitle, and document upload formatting & fallbacks", () => {
  it("formats multipart FormData cleanly for image and audio/video requests", () => {
    const imgFile = new File([new Uint8Array([137, 80, 78, 71])], "letter.png", {
      type: "image/png",
    });
    const form = buildMultimodalFormData(imgFile, {
      domain: "medical",
      tier: "tier2",
      sign_language: "hksl",
      civic_strict: true,
    });
    expect(form.get("file")).toBeInstanceOf(File);
    expect((form.get("file") as File).name).toBe("letter.png");
    expect(form.get("domain")).toBe("medical");
    expect(form.get("tier")).toBe("tier2");
    expect(form.get("tier_hint")).toBe("tier2");
    expect(form.get("sign_language")).toBe("hksl");
    expect(form.get("civic_strict")).toBe("true");
  });

  it("posts media uploads to /api/v3/multimodal/translate and parses synchronized segments", async () => {
    const fetchMock = vi.fn().mockResolvedValueOnce(
      Response.json({
        document_id: "mp4_123",
        source_format: "mp4",
        ingestor_backend: "faster_whisper",
        sign_language: "hksl",
        domain: "news",
        segments: [
          {
            start_s: 0.0,
            end_s: 3.4,
            text: "港鐵維持正常班次。",
            clauses: [],
            quantities: [],
            verification: {
              passed: true,
              checked_rules: ["V1", "V2", "V3", "V4", "V5", "V6"],
              rules: {},
              violations: [],
            },
            abstain: false,
            is_high_stakes: false,
            frames_emitted_allowed: true,
          },
          {
            start_s: 3.4,
            end_s: 7.2,
            text: "車費維持 HK$12。",
            clauses: [],
            quantities: [],
            verification: {
              passed: true,
              checked_rules: ["V1", "V2", "V3", "V4", "V5", "V6"],
              rules: {},
              violations: [],
            },
            abstain: false,
            is_high_stakes: false,
            frames_emitted_allowed: true,
          },
        ],
        abstain: false,
        frames_emitted_allowed: true,
      }),
    );
    vi.stubGlobal("fetch", fetchMock);

    const mediaFile = new File([new Uint8Array([0, 0, 0, 24, 102, 116, 121, 112])], "clip.mp4", {
      type: "video/mp4",
    });
    const result = await translateMultimodalFile(mediaFile, {
      domain: "news",
      tier: "auto",
      sign_language: "hksl",
    });

    expect(fetchMock).toHaveBeenCalledWith(
      "/api/v3/multimodal/translate",
      expect.objectContaining({ method: "POST" }),
    );
    expect(result.modality).toBe("audio_video");
    expect(result.segments).toHaveLength(2);
    expect(result.segments[0]).toMatchObject({
      start_s: 0,
      end_s: 3.4,
      text: "港鐵維持正常班次。",
      verified: true,
    });
    expect(result.verification?.passed).toBe(true);
  });

  it("falls back to instant client-side SRT timeline when bridge is offline", async () => {
    const fetchMock = vi.fn().mockRejectedValue(new TypeError("Network offline"));
    vi.stubGlobal("fetch", fetchMock);

    const srtFile = new File(
      ["1\n00:00:00,000 --> 00:00:02,800\n食飯\n\n2\n00:00:03,000 --> 00:00:06,200\n多謝大家。\n"],
      "family.srt",
      { type: "application/x-subrip" },
    );

    const result = await translateMultimodalFile(srtFile, {
      domain: "general",
      sign_language: "hksl",
    });

    expect(result.modality).toBe("subtitles");
    expect(result.fallbackMode).toBe("client_subtitle_preview");
    expect(result.segments).toHaveLength(2);
    expect(result.segments[0].text).toBe("食飯");
    expect(result.segments[1].text).toBe("多謝大家。");
  });

  it("falls back to /api/v3/doc/upload for PDF/DOCX when /api/v3/multimodal/translate returns 404", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(new Response("Not Found", { status: 404 }))
      .mockResolvedValueOnce(
        Response.json({
          document_id: "doc_pdf_1",
          source_sha256: "b".repeat(64),
          source_format: "pdf",
          ingestor_backend: "pypdf",
          sign_language: "hksl",
          domain: "civic_gov",
          block_count: 1,
          pii_span_count: 1,
          redacted_excerpt: "每名合資格長者可獲 HK$12,500 津貼。",
          tier_used: "tier2_pro_doc",
          initial_tier: "tier2_pro_doc",
          escalated_from: null,
          escalation_reason: null,
          latency_ms: 14,
          clauses: [],
          quantities: [],
          verification: {
            passed: true,
            checked_rules: ["V1", "V2", "V3", "V4", "V5", "V6"],
            rules: {},
            violations: [],
          },
          abstain: false,
          abstain_reason: null,
          abstain_reasons: [],
          is_high_stakes: true,
          frames_emitted_allowed: true,
          gate_action: "emit",
        }),
      );
    vi.stubGlobal("fetch", fetchMock);

    const pdfFile = new File(["%PDF-1.4\n%%EOF\n"], "notice.pdf", {
      type: "application/pdf",
    });
    const result = await translateMultimodalFile(pdfFile, {
      domain: "civic",
      tier: "tier2",
      sign_language: "hksl",
      civic_strict: true,
    });

    expect(fetchMock).toHaveBeenNthCalledWith(
      1,
      "/api/v3/multimodal/translate",
      expect.objectContaining({ method: "POST" }),
    );
    expect(fetchMock).toHaveBeenNthCalledWith(
      2,
      "/api/v3/doc/upload",
      expect.objectContaining({ method: "POST" }),
    );
    expect(result.fallbackMode).toBe("doc_upload_fallback");
    expect(result.pii_span_count).toBe(1);
    expect(result.requires_human_review).toBe(true);
  });

  it("preserves honest image preview fallback when OCR/VLM backend returns 503", async () => {
    const fetchMock = vi.fn().mockResolvedValueOnce(
      Response.json(
        {
          detail: {
            code: "unsupported_backend",
            message: "Install Pillow and Tesseract or configure a local VLM.",
          },
        },
        { status: 503 },
      ),
    );
    vi.stubGlobal("fetch", fetchMock);

    const imgFile = new File([new Uint8Array([137, 80, 78, 71])], "prescription.png", {
      type: "image/png",
    });
    const result = await translateMultimodalFile(imgFile, {
      domain: "medical",
      sign_language: "hksl",
    });

    expect(result.modality).toBe("image");
    expect(result.fallbackMode).toBe("image_preview_only");
    expect(result.requires_human_review).toBe(true);
    expect(result.statusNote).toContain("Tesseract");
  });
});

describe("6-point deterministic verification & clean terminology rendering", () => {
  const BANNED_TERMS_RE = /air[-\s]?gapped|clean-room|V1[\u2013\u2014-]V6|0\.0\s*mm\s*Pen\./i;

  it("summarizes and renders passing 6-point verification without legacy jargon", () => {
    const report: DocVerificationReport = {
      passed: true,
      checked_rules: ["V1", "V2", "V3", "V4", "V5", "V6"],
      rules: {
        V1: { passed: true, violation_count: 0 },
        V2: { passed: true, violation_count: 0 },
        V3: { passed: true, violation_count: 0 },
        V4: { passed: true, violation_count: 0 },
        V5: { passed: true, violation_count: 0 },
        V6: { passed: true, violation_count: 0 },
      },
      violations: [],
    };
    const summary = summarizeSixPointVerification(report, {
      abstain: false,
      isHighStakes: false,
    });
    expect(summary.status).toBe("verified");
    expect(summary.passedCount).toBe(6);
    expect(summary.requiresHumanReview).toBe(false);

    const html = renderToStaticMarkup(
      createElement(SixPointVerificationPanel, {
        summary,
        piiSpanCount: 2,
      }),
    );
    expect(html).toContain("6-point deterministic verification");
    expect(html).toContain("6/6 checks passed");
    expect(html).toContain("Numbers &amp; quantities");
    expect(html).toContain("Negation &amp; polarity");
    expect(html).toContain("Hong Kong PDPO (Cap. 486)");
    expect(html).not.toMatch(BANNED_TERMS_RE);
  });

  it("renders Human-in-the-loop review escalation badge on verification violations or abstention", () => {
    const failedReport: DocVerificationReport = {
      passed: false,
      checked_rules: ["V1", "V2", "V3", "V4", "V5", "V6"],
      rules: {
        V1: { passed: true, violation_count: 0 },
        V2: { passed: false, violation_count: 1 },
        V3: { passed: true, violation_count: 0 },
        V4: { passed: true, violation_count: 0 },
        V5: { passed: true, violation_count: 0 },
        V6: { passed: false, violation_count: 1 },
      },
      violations: [
        {
          rule: "V2",
          code: "NEGATION_MISMATCH",
          clause_id: "c1",
          message: "Prohibitive negation scope requires human interpreter review.",
          source_span: { lo: 0, hi: 12 },
        },
      ],
    };

    const summary = summarizeSixPointVerification(failedReport, {
      abstain: true,
      isHighStakes: true,
    });
    expect(summary.status).toBe("review_required");
    expect(summary.passedCount).toBe(4);
    expect(summary.requiresHumanReview).toBe(true);

    const html = renderToStaticMarkup(
      createElement(SixPointVerificationPanel, {
        summary,
        abstainReason: "High-stakes medical negation conflict",
      }),
    );
    expect(html).toContain("Human-in-the-loop review");
    expect(html).toContain("4/6 checks passed");
    expect(html).toContain("NEGATION_MISMATCH");
    expect(html).not.toMatch(BANNED_TERMS_RE);
  });

  it("renders CapabilityStrip, SubtitleTimelineRail, and MultimodalWorkbench cleanly with zero banned terminology", () => {
    const offlineCaps = buildOfflineCapabilities();
    const capHtml = renderToStaticMarkup(
      createElement(CapabilityStrip, { capabilities: offlineCaps }),
    );
    expect(capHtml).toContain("SRT / VTT");
    expect(capHtml).toContain("Image OCR");
    expect(capHtml).toContain("Audio / Video");
    expect(capHtml).not.toMatch(BANNED_TERMS_RE);

    const segments: MultimodalTimelineSegment[] = [
      {
        id: "seg-1",
        index: 1,
        start_s: 0,
        end_s: 3.2,
        text: "食飯",
        clauses: [],
        quantities: [],
        verified: true,
        abstain: false,
        is_high_stakes: false,
        abstain_reason: null,
        verification: null,
      },
    ];
    const railHtml = renderToStaticMarkup(
      createElement(SubtitleTimelineRail, {
        segments,
        activeIndex: 0,
        playingSequence: false,
        onSelectIndex: () => {},
        onToggleSequence: () => {},
      }),
    );
    expect(railHtml).toContain("00:00.0 → 00:03.2");
    expect(railHtml).toContain("食飯");
    expect(railHtml).not.toMatch(BANNED_TERMS_RE);

    const workbenchHtml = renderToStaticMarkup(
      createElement(MultimodalWorkbench, {
        sign: "hksl",
        onPlayClause: () => {},
      }),
    );
    expect(workbenchHtml).toContain("Multimodal Sign Translation Workbench");
    expect(workbenchHtml).toContain("Private on-premise");
    expect(workbenchHtml).toContain("Hong Kong PDPO (Cap. 486)");
    expect(workbenchHtml).toContain("Real-time 3D sign language generation");
    expect(workbenchHtml).toContain("6-point deterministic verification");
    expect(workbenchHtml).toMatch(/human-in-the-loop review/i);
    expect(workbenchHtml).not.toMatch(BANNED_TERMS_RE);
  });
});

describe("Bridge safety decisions", () => {
  const meta = { modality: "subtitles", signLanguage: "hksl", domain: "general" } as const;
  const verification = {
    passed: true, checked_rules: ["V1", "V2", "V3", "V4", "V5", "V6"], rules: {}, violations: [],
  };

  it("preserves a per-cue playback veto even when the top level allows motion", () => {
    const result = normalizeMultimodalTranslateResponse({
      abstain: false, frames_emitted_allowed: true, requires_human_review: false,
      segments: [{ start_s: 0, end_s: 1, text: "Hello", verification, frames_emitted_allowed: false }],
    }, meta);
    expect(result.frames_emitted_allowed).toBe(false);
    expect(result.requires_human_review).toBe(true);
    expect(result.segments[0].abstain).toBe(true);
  });

  it("keeps the review flag on a high-stakes result even if the verifier passed", () => {
    const result = normalizeMultimodalTranslateResponse({
      verification, is_high_stakes: true, abstain: false,
    }, meta);
    expect(result.requires_human_review).toBe(true);
  });

  it("maps the verifier's quantity rule and never promotes a partial report to six passes", () => {
    const summary = summarizeSixPointVerification({ ...verification, checked_rules: ["V2"] });
    expect(summary.status).toBe("review_required");
    expect(summary.passedCount).toBe(1);
    expect(summary.checks.find((check) => check.passed)?.label).toBe("Numbers & quantities");
  });
});
