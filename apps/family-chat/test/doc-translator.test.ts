import { afterEach, describe, expect, it, vi } from "vitest";
import {
  fetchDocHealth,
  formatExactRational,
  formatQuantityObligation,
  getActiveNmmCues,
  getStatus6Meta,
  translateDocumentText,
  uploadDocumentFile,
  type QuantityObligationV2,
} from "../src/DocumentTranslator";

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("DocumentTranslator helpers & /api/v3/doc contract", () => {
  it("formats zero-float exact rationals cleanly without floating-point drift", () => {
    expect(formatExactRational(12500, 1)).toBe("12,500");
    expect(formatExactRational(31, 2)).toBe("15.5");
    expect(formatExactRational(1, 3)).toBe("1/3");
    expect(formatExactRational(5, 4)).toBe("1.25");

    const hkd: QuantityObligationV2 = {
      obligation_id: "q1",
      kind: "currency",
      surface: "HK$12,500",
      span: { lo: 0, hi: 9 },
      value_num: 12500,
      value_den: 1,
      range_hi_num: null,
      range_hi_den: null,
      literal_id: null,
      unit_canonical: "HKD",
      inequality: "eq",
      glosses: ["一", "萬", "二", "千", "五", "百_UNIT", "港元"],
      numeral_glosses: ["一", "萬", "二", "千", "五", "百_UNIT"],
      range_hi_glosses: [],
    };
    expect(formatQuantityObligation(hkd)).toBe("12,500 HKD");

    const pct: QuantityObligationV2 = {
      ...hkd,
      obligation_id: "q2",
      kind: "percentage",
      surface: "15.5%",
      value_num: 31,
      value_den: 2,
      unit_canonical: "percent",
      inequality: "ge",
    };
    expect(formatQuantityObligation(pct)).toBe("≥ 15.5%");

    const hotline: QuantityObligationV2 = {
      ...hkd,
      obligation_id: "q3",
      kind: "phone_hotline",
      surface: "1823",
      value_num: null,
      value_den: null,
      literal_id: "1823",
      unit_canonical: null,
    };
    expect(formatQuantityObligation(hotline)).toBe("1823");
  });

  it("maps all 6-way Status6 codes including canonical backend and UI alias names", () => {
    expect(getStatus6Meta("ASSERTED")).toMatchObject({ code: "AFFIRMED", tone: "affirmed" });
    expect(getStatus6Meta("AFFIRMED")).toMatchObject({ code: "AFFIRMED", tone: "affirmed" });
    expect(getStatus6Meta("NEGATED")).toMatchObject({ code: "NEGATED", tone: "negated" });
    expect(getStatus6Meta("NOT_YET")).toMatchObject({ code: "NOT_YET", tone: "not-yet" });
    expect(getStatus6Meta("PROHIBITED")).toMatchObject({ code: "PROHIBITED", tone: "prohibited" });
    expect(getStatus6Meta("NOT_REQUIRED")).toMatchObject({ code: "NOT_REQUIRED", tone: "not-required" });
    expect(getStatus6Meta("UNSPECIFIED")).toMatchObject({ code: "UNCERTAIN", tone: "uncertain" });
    expect(getStatus6Meta("UNCERTAIN")).toMatchObject({ code: "UNCERTAIN", tone: "uncertain" });
  });

  it("enforces Sze (2022) HKSL no-headshake rule when extracting active NMM cues", () => {
    expect(
      getActiveNmmCues({
        sign_language: "hksl",
        use_headshake: true,
        neg_backward_tilt: true,
        polar_brow_raise: false,
        wh_brow_raise_gaze: true,
        conditional_brow_forward: false,
        topic_brow_raise: false,
        role_shift_target: "L_NEAR_LEFT",
      }),
    ).toEqual(["後仰否定", "疑問揚眉注視", "角色轉換 L_NEAR_LEFT"]);
  });

  it("calls /api/v3/doc/health, /api/v3/doc/translate, and /api/v3/doc/upload with exact schema", async () => {
    const mockResp = {
      document_id: "doc_test",
      source_sha256: "a".repeat(64),
      source_format: "markdown",
      ingestor_backend: "markdown_stdlib",
      sign_language: "hksl",
      domain: "civic_gov",
      block_count: 1,
      pii_span_count: 0,
      redacted_excerpt: "長者唔使排隊。",
      tier_used: "tier2_pro_doc",
      initial_tier: "tier2_pro_doc",
      escalated_from: null,
      escalation_reason: null,
      latency_ms: 4.5,
      clauses: [],
      quantities: [],
      verification: { passed: true, checked_rules: ["V1", "V2", "V3", "V4", "V5", "V6"], rules: {}, violations: [] },
      abstain: false,
      abstain_reason: null,
      abstain_reasons: [],
      is_high_stakes: true,
      frames_emitted_allowed: true,
      gate_action: "emit",
    };

    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        Response.json({
          status: "ok",
          package: "opendeaf_doc_translator",
          supported_formats: ["txt", "md", "html", "docx", "pdf"],
          license_firewall: "apache-2.0-clean-room",
        }),
      )
      .mockResolvedValueOnce(Response.json(mockResp))
      .mockResolvedValueOnce(Response.json({ ...mockResp, source_format: "pdf" }));

    vi.stubGlobal("fetch", fetchMock);

    const health = await fetchDocHealth();
    expect(health.status).toBe("ok");
    expect(fetchMock).toHaveBeenNthCalledWith(1, "/api/v3/doc/health", { signal: undefined });

    const translated = await translateDocumentText({
      text: "長者唔使排隊。",
      domain: "civic",
      civic_strict: true,
      sign_language: "hksl",
    });
    expect(translated.document_id).toBe("doc_test");
    expect(fetchMock).toHaveBeenNthCalledWith(
      2,
      "/api/v3/doc/translate",
      expect.objectContaining({ method: "POST" }),
    );

    const file = new File(["%PDF-1.4\n%%EOF\n"], "notice.pdf", {
      type: "application/pdf",
    });
    const uploaded = await uploadDocumentFile(file, {
      domain: "civic",
      civic_strict: true,
      sign_language: "hksl",
    });
    expect(uploaded.source_format).toBe("pdf");
    const uploadCall = fetchMock.mock.calls[2];
    expect(uploadCall[0]).toBe("/api/v3/doc/upload");
    expect(uploadCall[1].body).toBeInstanceOf(FormData);
    expect((uploadCall[1].body as FormData).get("civic_strict")).toBe("true");
  });
});
