import CryptoKit
import Foundation
import simd
import XCTest

@testable import OpenDeaf

final class DocAndOfflineRuntimeTests: XCTestCase {

  // MARK: - Phase 3B: DocTranslateResponse & Contract Decoding

  func testDecodeDocHealthResponse() throws {
    let json = """
    {
      "status": "ok",
      "package": "opendeaf_doc_translator",
      "supported_formats": ["txt", "md", "html", "docx", "pdf"],
      "license_firewall": "apache-2.0-clean-room"
    }
    """
    let decoded = try JSONDecoder().decode(DocHealthResponse.self, from: Data(json.utf8))
    XCTAssertTrue(decoded.isHealthy)
    XCTAssertEqual(decoded.package, "opendeaf_doc_translator")
    XCTAssertEqual(decoded.supportedFormats, ["txt", "md", "html", "docx", "pdf"])
    XCTAssertEqual(decoded.licenseFirewall, "apache-2.0-clean-room")
  }

  func testDecodeFullDocTranslateResponseAndStatus6AndExactRationals() throws {
    let json = """
    {
      "document_id": "doc_a1b2c3d4e5f6",
      "source_sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
      "source_format": "markdown",
      "ingestor_backend": "markdown_stdlib",
      "sign_language": "hksl",
      "domain": "civic_gov",
      "block_count": 3,
      "pii_span_count": 0,
      "redacted_excerpt": "每名申請人可獲 HK$12,500 津貼，恒指上升 15.5%，仲未截止，長者唔使排隊。",
      "tier_used": "tier2_pro_doc",
      "initial_tier": "tier2_pro_doc",
      "escalated_from": null,
      "escalation_reason": null,
      "latency_ms": 14.25,
      "clauses": [
        {
          "clause_id": "c_001",
          "block_id": "b_001",
          "parent_clause_id": null,
          "nesting_depth": 0,
          "epoch_id": 0,
          "discontinuity_before": false,
          "relation": "ROOT",
          "source_span": {"lo": 0, "hi": 20},
          "text": "每名申請人可獲 HK$12,500 津貼",
          "status6": "ASSERTED",
          "nmm_controls": {
            "sign_language": "hksl",
            "use_headshake": false,
            "neg_backward_tilt": false,
            "polar_brow_raise": false,
            "wh_brow_raise_gaze": false,
            "conditional_brow_forward": false,
            "topic_brow_raise": true,
            "role_shift_target": null
          },
          "quantities": [
            {
              "obligation_id": "q_001",
              "kind": "currency",
              "surface": "HK$12,500",
              "span": {"lo": 8, "hi": 17},
              "value_num": 12500,
              "value_den": 1,
              "range_hi_num": null,
              "range_hi_den": null,
              "literal_id": null,
              "unit_canonical": "HKD",
              "inequality": "eq",
              "glosses": ["一", "萬", "二", "千", "五", "百_UNIT", "港元"],
              "numeral_glosses": ["一", "萬", "二", "千", "五", "百_UNIT"],
              "range_hi_glosses": []
            },
            {
              "obligation_id": "q_002",
              "kind": "percentage",
              "surface": "15.5%",
              "span": {"lo": 18, "hi": 23},
              "value_num": 31,
              "value_den": 2,
              "range_hi_num": null,
              "range_hi_den": null,
              "literal_id": null,
              "unit_canonical": "percent",
              "inequality": "eq",
              "glosses": ["十五", "點", "五", "百分比"],
              "numeral_glosses": ["十五", "點", "五"],
              "range_hi_glosses": []
            }
          ],
          "loci_assignments": [
            {
              "entity_id": "e_1",
              "entity": "醫生",
              "slot": "L_NEAR_LEFT",
              "legacy_slot": "left_front",
              "coords_3d": [-0.3, 0.1, 0.4],
              "transition_kind": "establish",
              "anchor_gloss": "醫生",
              "role": "actor"
            }
          ],
          "directional_arcs": [
            {
              "verb_gloss": "轉介",
              "actor_surface": "醫生",
              "recipient_surface": "病人",
              "actor_entity_id": "e_1",
              "recipient_entity_id": "e_2",
              "actor_locus": "L_NEAR_LEFT",
              "recipient_locus": "L_NEAR_RIGHT",
              "source_span": {"lo": 0, "hi": 10}
            }
          ],
          "gloss_tokens": ["申請人", "一", "萬", "二", "千", "五", "百_UNIT", "港元", "津貼"],
          "confidence": 0.98,
          "stream_payload": {
            "type": "synthesize",
            "text": "每名申請人可獲 HK$12,500 津貼",
            "sign_language": "hksl",
            "nmm_tags": [],
            "capabilities": ["provenance_v1", "clause_plan_v1", "incremental_commits_v1", "civic_receipt_v1"],
            "is_high_stakes": true,
            "plan": [
              {
                "text": "每名申請人可獲 HK$12,500 津貼",
                "nmm_tags": [],
                "char_start": 0,
                "char_end": 20,
                "source_span_id": "doc_a1b2c3d4e5f6:c_001:0-20",
                "is_high_stakes": true
              }
            ]
          }
        },
        {
          "clause_id": "c_002",
          "block_id": "b_002",
          "parent_clause_id": null,
          "nesting_depth": 0,
          "epoch_id": 0,
          "discontinuity_before": false,
          "relation": "SEQUENCE",
          "source_span": {"lo": 21, "hi": 27},
          "text": "現時仲未截止",
          "status6": "NOT_YET",
          "nmm_controls": {
            "sign_language": "hksl",
            "use_headshake": false,
            "neg_backward_tilt": true,
            "polar_brow_raise": false,
            "wh_brow_raise_gaze": false,
            "conditional_brow_forward": false,
            "topic_brow_raise": false,
            "role_shift_target": null
          },
          "quantities": [],
          "loci_assignments": [],
          "directional_arcs": [],
          "gloss_tokens": ["現在", "截止", "未"],
          "confidence": 0.96,
          "stream_payload": {
            "type": "synthesize",
            "text": "現時仲未截止",
            "sign_language": "hksl",
            "nmm_tags": [],
            "capabilities": ["provenance_v1", "clause_plan_v1", "incremental_commits_v1", "civic_receipt_v1"],
            "is_high_stakes": true,
            "plan": [
              {
                "text": "現時仲未截止",
                "nmm_tags": [],
                "char_start": 0,
                "char_end": 6,
                "source_span_id": "doc_a1b2c3d4e5f6:c_002:21-27",
                "is_high_stakes": true
              }
            ]
          }
        },
        {
          "clause_id": "c_003",
          "block_id": "b_003",
          "parent_clause_id": null,
          "nesting_depth": 0,
          "epoch_id": 0,
          "discontinuity_before": false,
          "relation": "SEQUENCE",
          "source_span": {"lo": 28, "hi": 34},
          "text": "長者唔使排隊",
          "status6": "NOT_REQUIRED",
          "nmm_controls": {
            "sign_language": "hksl",
            "use_headshake": false,
            "neg_backward_tilt": true,
            "polar_brow_raise": false,
            "wh_brow_raise_gaze": false,
            "conditional_brow_forward": false,
            "topic_brow_raise": false,
            "role_shift_target": null
          },
          "quantities": [],
          "loci_assignments": [],
          "directional_arcs": [],
          "gloss_tokens": ["長者", "排隊", "唔使"],
          "confidence": 0.97,
          "stream_payload": null
        }
      ],
      "quantities": [],
      "verification": {
        "passed": true,
        "checked_rules": ["V1", "V2", "V3", "V4", "V5", "V6"],
        "rules": {
          "V1": {"passed": true, "violation_count": 0},
          "V2": {"passed": true, "violation_count": 0},
          "V3": {"passed": true, "violation_count": 0},
          "V4": {"passed": true, "violation_count": 0},
          "V5": {"passed": true, "violation_count": 0},
          "V6": {"passed": true, "violation_count": 0}
        },
        "violations": []
      },
      "abstain": false,
      "abstain_reason": null,
      "abstain_reasons": [],
      "is_high_stakes": true,
      "frames_emitted_allowed": true,
      "gate_action": "emit",
      "wire_event": {
        "type": "plan_verified",
        "action": "emit",
        "doc_id": "doc_a1b2c3d4e5f6",
        "source_sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        "planner_tier": "tier2_pro_doc",
        "clauses": 3
      }
    }
    """
    let res = try JSONDecoder().decode(DocTranslateResponse.self, from: Data(json.utf8))
    XCTAssertEqual(res.documentId, "doc_a1b2c3d4e5f6")
    XCTAssertEqual(res.domain, "civic_gov")
    XCTAssertEqual(res.tierUsed, "tier2_pro_doc")
    XCTAssertEqual(res.clauses.count, 3)
    XCTAssertTrue(res.isHighStakes)
    XCTAssertFalse(res.abstain)
    XCTAssertTrue(res.verification.passed)
    XCTAssertEqual(res.verification.checkedRules.count, 6)
    XCTAssertEqual(res.wireEvent?.type, "plan_verified")

    let c1 = res.clauses[0]
    XCTAssertEqual(c1.status6, .asserted)
    XCTAssertEqual(c1.status6.displayCode, "AFFIRMED")
    XCTAssertEqual(c1.quantities.count, 2)
    XCTAssertEqual(c1.quantities[0].formattedExactSummary, "12,500 HKD")
    XCTAssertEqual(c1.quantities[1].formattedExactSummary, "15.5%")
    XCTAssertEqual(c1.directionalArcs.first?.verbGloss, "轉介")
    XCTAssertEqual(c1.lociAssignments.first?.coords3D.count, 3)
    XCTAssertEqual(c1.streamPayload?.type, "synthesize")

    XCTAssertEqual(res.clauses[1].status6, .notYet)
    XCTAssertTrue(res.clauses[1].nmmControls.negBackwardTilt)
    XCTAssertFalse(res.clauses[1].nmmControls.useHeadshake)
    XCTAssertEqual(res.clauses[1].nmmControls.activeCues, ["後仰否定"])

    XCTAssertEqual(res.clauses[2].status6, .notRequired)
    XCTAssertNil(res.clauses[2].streamPayload)

    // Verify both backend canonical codes and UI aliases decode identically.
    let aliases = try JSONDecoder().decode(
      [ClauseStatus6].self,
      from: Data(#"["ASSERTED","AFFIRMED","NEGATED","NOT_YET","PROHIBITED","NOT_REQUIRED","UNSPECIFIED","UNCERTAIN"]"#.utf8)
    )
    XCTAssertEqual(
      aliases,
      [.asserted, .asserted, .negated, .notYet, .prohibited, .notRequired, .unspecified, .unspecified]
    )
  }

  func testDecodeFailClosedAbstainResponseWithPIIRedaction() throws {
    let json = """
    {
      "document_id": "doc_pii_abstain",
      "source_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      "source_format": "txt",
      "ingestor_backend": "txt_stdlib",
      "sign_language": "hksl",
      "domain": "medical",
      "block_count": 1,
      "pii_span_count": 2,
      "redacted_excerpt": "醫生同病人 [HKID] 見面，佢要食藥 500mg，聯絡 [HK_PHONE]。",
      "tier_used": "tier2_pro_doc",
      "initial_tier": "tier2_pro_doc",
      "escalated_from": null,
      "escalation_reason": null,
      "latency_ms": 9.8,
      "clauses": [],
      "quantities": [],
      "verification": {
        "passed": false,
        "checked_rules": ["V1", "V2", "V3", "V4", "V5", "V6"],
        "rules": {
          "V6": {"passed": false, "violation_count": 1}
        },
        "violations": [
          {
            "rule": "V6",
            "code": "V6_SECTION_10B_CONFLICT",
            "clause_id": "c_001",
            "message": "Bilingual conflict",
            "source_span": {"lo": 0, "hi": 10}
          }
        ]
      },
      "abstain": true,
      "abstain_reason": "V6_SECTION_10B_CONFLICT; ambiguous_pronoun_in_high_stakes",
      "abstain_reasons": ["V6_SECTION_10B_CONFLICT", "ambiguous_pronoun_in_high_stakes"],
      "is_high_stakes": true,
      "frames_emitted_allowed": false,
      "gate_action": "abstain_to_human",
      "wire_event": {
        "type": "abstain",
        "action": "abstain_to_human",
        "frames": 0,
        "reasons": ["V6_SECTION_10B_CONFLICT"]
      }
    }
    """
    let res = try JSONDecoder().decode(DocTranslateResponse.self, from: Data(json.utf8))
    XCTAssertTrue(res.abstain)
    XCTAssertFalse(res.framesEmittedAllowed)
    XCTAssertEqual(res.piiSpanCount, 2)
    XCTAssertEqual(res.gateAction, "abstain_to_human")
    XCTAssertEqual(res.wireEvent?.type, "abstain")
    XCTAssertEqual(res.wireEvent?.frames, 0)
    XCTAssertEqual(res.verification.violations.first?.code, "V6_SECTION_10B_CONFLICT")
  }

  func testDocTranslateClientMultipartUploadAndJSONTranslate() async throws {
    let config = URLSessionConfiguration.ephemeral
    config.protocolClasses = [DocAPIStubProtocol.self]
    let session = URLSession(configuration: config)
    let client = DocTranslateClient(session: session)

    DocAPIStubProtocol.reset()
    let health = try await client.docHealth(serverURL: "http://127.0.0.1:8731")
    XCTAssertTrue(health.isHealthy)
    XCTAssertEqual(DocAPIStubProtocol.lastPath, "/api/v3/doc/health")

    let translated = try await client.translateDocument(
      serverURL: "http://127.0.0.1:8731",
      text: "# 通知\n\n長者唔使排隊。",
      filename: "notice.md",
      signLanguage: .hksl,
      domain: .civic,
      civicStrict: true
    )
    XCTAssertEqual(DocAPIStubProtocol.lastPath, "/api/v3/doc/translate")
    XCTAssertEqual(translated.documentId, "doc_stub_1")
    XCTAssertEqual(translated.clauses.first?.status6, .notRequired)

    let uploaded = try await client.uploadDocument(
      serverURL: "http://127.0.0.1:8731",
      fileData: Data("%PDF-1.4\n%%EOF\n".utf8),
      filename: "notice.pdf",
      signLanguage: .hksl,
      domain: .civic,
      civicStrict: true
    )
    XCTAssertEqual(DocAPIStubProtocol.lastPath, "/api/v3/doc/upload")
    XCTAssertTrue(DocAPIStubProtocol.lastContentType?.starts(with: "multipart/form-data; boundary=") == true)
    XCTAssertTrue(DocAPIStubProtocol.lastBodyString?.contains("filename=\"notice.pdf\"") == true)
    XCTAssertTrue(DocAPIStubProtocol.lastBodyString?.contains("name=\"civic_strict\"") == true)
    XCTAssertEqual(uploaded.sourceFormat, "pdf")
  }

  // MARK: - Phase 2: OfflineBundleManifest & MANIFEST.sha256 Verification

  func testDecodeOfflineBundleManifestExactSchema() throws {
    let json = """
    {
      "schema": "opendeaf.edge.bundle.v1",
      "model_name": "OpenDeaf1-0.8B",
      "offline_100pct": true,
      "components": {
        "planner": {
          "dir": "planner",
          "weights_file": "planner/model_int4.safetensors",
          "quantization_config": "planner/quantization_config.json",
          "config_file": "planner/config.json",
          "tokenizer_files": ["tokenizer.json", "tokenizer_config.json"],
          "strip_visual": true,
          "lora_merged": true,
          "lora_sha256": "deadbeef"
        },
        "motion_cfm": {
          "weights_file": "motion_cfm_fp16.safetensors",
          "config_file": "cfm_config.json",
          "dtype": "float16"
        },
        "motion_vae": {
          "weights_file": "motion_vae_fp16.safetensors",
          "config_file": "vae_config.json",
          "dtype": "float16"
        },
        "latent_stats": {
          "weights_file": "latent_stats.safetensors",
          "dtype": "float32"
        },
        "lexicon": {
          "bank_file": "lexicon/hksl_bank.pt"
        }
      },
      "optional_exports": {
        "mlx_int4": {"status": "skipped_missing_optional_dep", "dependency": "mlx_lm"},
        "onnx_fp16": {"status": "skipped_missing_optional_dep", "dependency": "onnx"},
        "coreml_fp16": {
          "status": "exported",
          "motion_vae_decode": "MotionVAEDecode.mlpackage",
          "motion_cfm_step": "MotionCFMStep.mlpackage",
          "size_mb": 42.5
        }
      },
      "disk_budget": {
        "planner_int4_mb": 462.15,
        "cfm_fp16_mb": 63.4,
        "vae_fp16_mb": 19.2,
        "latent_stats_mb": 0.001,
        "lexicon_mb": 14.8,
        "edge_runtimes_mb": 0.0,
        "core_components_sum_mb": 559.551,
        "uncompressed_fp32_mb": 3420.0,
        "total_compression_vs_fp32": 6.112,
        "budget_target_mb": 590.0,
        "total_bundle_mb": 561.2,
        "within_budget": true
      },
      "elapsed_s": 12.345
    }
    """
    let manifest = try JSONDecoder().decode(OfflineBundleManifest.self, from: Data(json.utf8))
    XCTAssertEqual(manifest.schema, OfflineBundleManifest.expectedSchema)
    XCTAssertEqual(manifest.modelName, "OpenDeaf1-0.8B")
    XCTAssertTrue(manifest.offline100Pct)
    XCTAssertEqual(manifest.diskBudget.plannerInt4Mb, 462.15, accuracy: 0.001)
    XCTAssertEqual(manifest.diskBudget.cfmFp16Mb, 63.4, accuracy: 0.001)
    XCTAssertEqual(manifest.diskBudget.vaeFp16Mb, 19.2, accuracy: 0.001)
    XCTAssertEqual(manifest.diskBudget.lexiconMb, 14.8, accuracy: 0.001)
    XCTAssertEqual(manifest.diskBudget.totalBundleMb, 561.2, accuracy: 0.001)
    XCTAssertTrue(manifest.diskBudget.isWithinBudget)
    XCTAssertEqual(manifest.optionalExports?.coremlFp16?.motionCfmStep, "MotionCFMStep.mlpackage")
  }

  func testManifestSHA256VerificationAcceptsValidAndRejectsTamperedOrExtraFiles() throws {
    let tempRoot = FileManager.default.temporaryDirectory
      .appendingPathComponent("opendeaf-bundle-test-\(UUID().uuidString)", isDirectory: true)
    let bundleDir = tempRoot.appendingPathComponent("OpenDeaf1-0.8B.opendeaf", isDirectory: true)
    defer { try? FileManager.default.removeItem(at: tempRoot) }

    try createSealedTestBundle(at: bundleDir, schema: OfflineBundleManifest.expectedSchema)

    // 1. Valid sealed bundle passes SHA-256 verification.
    let verified = try OfflineBundleManager.verifyBundle(at: bundleDir)
    XCTAssertEqual(verified.manifest.modelName, "OpenDeaf1-0.8B")
    XCTAssertEqual(verified.verifiedFileCount, 7)
    XCTAssertTrue(verified.isWithinBudget)
    XCTAssertEqual(verified.manifest.diskBudget.totalBundleMb, 558.4, accuracy: 0.01)

    // 2. Tampering with 1 byte inside motion_cfm_fp16.safetensors MUST fail with checksumMismatch.
    let cfmPath = bundleDir.appendingPathComponent("motion_cfm_fp16.safetensors")
    let originalCFM = try Data(contentsOf: cfmPath)
    var tamperedCFM = originalCFM
    tamperedCFM[0] ^= 0xFF
    try tamperedCFM.write(to: cfmPath)

    XCTAssertThrowsError(try OfflineBundleManager.verifyBundle(at: bundleDir)) { error in
      guard case OfflineBundleError.checksumMismatch(let file, _, _) = error else {
        return XCTFail("Expected checksumMismatch, got \(error)")
      }
      XCTAssertEqual(file, "motion_cfm_fp16.safetensors")
    }

    // Restore file and verify it passes again.
    try originalCFM.write(to: cfmPath)
    _ = try OfflineBundleManager.verifyBundle(at: bundleDir)

    // 3. Injecting an unlisted rogue file MUST fail with inventoryMismatch.
    let rogue = bundleDir.appendingPathComponent("unlisted_payload.bin")
    try Data("rogue".utf8).write(to: rogue)
    XCTAssertThrowsError(try OfflineBundleManager.verifyBundle(at: bundleDir)) { error in
      guard case OfflineBundleError.inventoryMismatch(let missing, let extra) = error else {
        return XCTFail("Expected inventoryMismatch, got \(error)")
      }
      XCTAssertTrue(missing.isEmpty)
      XCTAssertEqual(extra, ["unlisted_payload.bin"])
    }
    try FileManager.default.removeItem(at: rogue)

    // 4. Deleting a listed file MUST fail with inventoryMismatch.
    let vaePath = bundleDir.appendingPathComponent("motion_vae_fp16.safetensors")
    let originalVAE = try Data(contentsOf: vaePath)
    try FileManager.default.removeItem(at: vaePath)
    XCTAssertThrowsError(try OfflineBundleManager.verifyBundle(at: bundleDir)) { error in
      guard case OfflineBundleError.inventoryMismatch(let missing, let extra) = error else {
        return XCTFail("Expected inventoryMismatch, got \(error)")
      }
      XCTAssertEqual(missing, ["motion_vae_fp16.safetensors"])
      XCTAssertTrue(extra.isEmpty)
    }
    try originalVAE.write(to: vaePath)

    // 5. Wrong schema in bundle_manifest.json (even if sealed) MUST fail with unsupportedSchema.
    let badSchemaDir = tempRoot.appendingPathComponent("BadSchema.opendeaf", isDirectory: true)
    try createSealedTestBundle(at: badSchemaDir, schema: "opendeaf.edge.bundle.v999")
    XCTAssertThrowsError(try OfflineBundleManager.verifyBundle(at: badSchemaDir)) { error in
      guard case OfflineBundleError.unsupportedSchema(let found, let expected) = error else {
        return XCTFail("Expected unsupportedSchema, got \(error)")
      }
      XCTAssertEqual(found, "opendeaf.edge.bundle.v999")
      XCTAssertEqual(expected, OfflineBundleManifest.expectedSchema)
    }
  }

  @MainActor
  func testOfflineBundleManagerDiscoveryAndAirplaneModeFallback() async throws {
    let tempRoot = FileManager.default.temporaryDirectory
      .appendingPathComponent("opendeaf-manager-test-\(UUID().uuidString)", isDirectory: true)
    let bundleDir = tempRoot.appendingPathComponent("OpenDeaf1-0.8B.opendeaf", isDirectory: true)
    defer { try? FileManager.default.removeItem(at: tempRoot) }

    try createSealedTestBundle(at: bundleDir, schema: OfflineBundleManifest.expectedSchema)

    let suiteName = "OpenDeafOfflineTest.\(UUID().uuidString)"
    let defaults = try XCTUnwrap(UserDefaults(suiteName: suiteName))
    defer { defaults.removePersistentDomain(forName: suiteName) }

    let manager = OfflineBundleManager(
      userDefaults: defaults,
      searchDirectories: [tempRoot],
      autoScan: true
    )

    await manager.waitForScan()
    XCTAssertEqual(manager.installedBundles.count, 1)
    XCTAssertEqual(manager.activeBundle?.name, "OpenDeaf1-0.8B")
    XCTAssertTrue(manager.activeBundle?.isVerified == true)
    XCTAssertTrue(manager.verificationState.isVerified)
    XCTAssertFalse(manager.offlineModeEnabled)

    let vm = AppViewModel(
      autoScheduleInitialPlan: false,
      offlineBundleManager: manager
    )
    manager.offlineModeEnabled = true
    XCTAssertTrue(defaults.bool(forKey: OfflineBundleManager.offlineModeDefaultsKey))

    vm.refreshHealth()
    XCTAssertFalse(vm.health.reachable)
    XCTAssertEqual(vm.health.neuralBackend, "offline-bundle")
    XCTAssertNil(vm.health.errorMessage)
  }

  // MARK: - Track 2: Apple-Native Manifest, Offline Planner, Latent Stats & Studio Micro-Motion

  func testDecodeRealAppleNativeManifestWithNullQuantConfig() throws {
    let json = """
    {
      "schema": "opendeaf.edge.bundle.v1",
      "model_name": "OpenDeaf1-0.8B-v2",
      "runtime_format": "apple_mlx_coreml",
      "offline_100pct": true,
      "components": {
        "planner": {
          "dir": "planner",
          "weights_file": "planner/mlx_int4",
          "quantization_config": null,
          "config_file": "planner/config.json",
          "tokenizer_files": ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja"],
          "strip_visual": true,
          "lora_merged": true,
          "lora_sha256": "ca5bdc1f3716d7118e0f30762fa609b38282795958a76edc211ba7aa84e8a4d1",
          "quantization": {
            "format": "mlx_int4",
            "total_fp32_bytes": 3009572096
          }
        },
        "motion_cfm": {
          "weights_file": "edge_runtimes/coreml/MotionCFMStep.mlpackage",
          "config_file": "cfm_config.json",
          "dtype": "float16"
        },
        "motion_vae": {
          "weights_file": "edge_runtimes/coreml/MotionVAEDecode.mlpackage",
          "config_file": "vae_config.json",
          "dtype": "float32_coreml_geom"
        },
        "latent_stats": {
          "weights_file": "latent_stats.safetensors",
          "dtype": "float32"
        },
        "lexicon": {
          "bank_file": "lexicon/hksl_lexicon_bank_4234_v3_civic.pt"
        }
      },
      "optional_exports": {
        "coreml_fp16": {
          "status": "exported",
          "cfm_precision": "float16",
          "vae_precision": "float32_exact_geometry",
          "motion_cfm_step": "MotionCFMStep.mlpackage",
          "motion_vae_decode": "MotionVAEDecode.mlpackage",
          "sample_cond_len": 64,
          "sample_frames": 90,
          "size_mb": 79.5362
        },
        "mlx_int4": {
          "status": "exported",
          "path": "planner/mlx_int4",
          "size_mb": 423.5162
        }
      },
      "disk_budget": {
        "budget_target_mb": 590.0,
        "cfm_fp16_mb": 0.0,
        "core_components_sum_mb": 566.2567,
        "edge_runtimes_mb": 79.5362,
        "latent_stats_mb": 0.001091,
        "lexicon_mb": 63.2032,
        "mlx_int4_mb": 423.5162,
        "planner_int4_mb": 0.0,
        "total_bundle_mb": 588.11,
        "total_compression_vs_fp32": 5.4581,
        "uncompressed_fp32_mb": 3090.7125,
        "vae_fp16_mb": 0.0,
        "within_budget": true
      },
      "elapsed_s": 32.116
    }
    """
    let manifest = try JSONDecoder().decode(OfflineBundleManifest.self, from: Data(json.utf8))
    XCTAssertTrue(manifest.isAppleNativeBundle)
    XCTAssertEqual(manifest.modelName, "OpenDeaf1-0.8B-v2")
    XCTAssertNil(manifest.components.planner.quantizationConfig)
    XCTAssertEqual(manifest.components.planner.quantization?.format, "mlx_int4")
    XCTAssertEqual(manifest.diskBudget.effectivePlannerMb, 423.5162, accuracy: 0.001)
    XCTAssertEqual(manifest.diskBudget.effectiveMotionRuntimeMb, 79.5362, accuracy: 0.001)
    XCTAssertTrue(manifest.diskBudget.isWithinBudget)
    XCTAssertEqual(manifest.optionalExports?.coremlFp16?.sampleFrames, 90)
    XCTAssertEqual(manifest.optionalExports?.coremlFp16?.sampleCondLen, 64)
  }

  func testOfflineCantonesePlannerStatus6AndSze2022Idioms() async throws {
    let planner = MLXSwiftPlannerAdapter(mlxModelDirectory: nil)

    // 1. False-negation idioms -> ASSERTED (never NEGATED)
    let progress = await planner.plan(text: "香港不斷進步", signLanguage: .hksl, explicitNMMTags: [])
    XCTAssertEqual(progress.status6, .asserted)
    XCTAssertTrue(progress.matchedFalseNegationIdioms.contains("不斷進步"))
    XCTAssertFalse(progress.nmmControls.useHeadshake)
    XCTAssertFalse(progress.nmmControls.negBackwardTilt)
    XCTAssertEqual(progress.discourseState128.count, 128)
    XCTAssertEqual(progress.discourseState128[0], 1.0)
    XCTAssertEqual(progress.discourseState128[6], 1.0)
    XCTAssertEqual(progress.condTokens64x2560.count, 64 * 2560)
    XCTAssertTrue(progress.condTokens64x2560.allSatisfy(\.isFinite))

    let polite = await planner.plan(text: "唔該晒，無問題", signLanguage: .hksl, explicitNMMTags: [])
    XCTAssertEqual(polite.status6, .asserted)

    // 2. Double negation -> ASSERTED
    let doubleNeg = await planner.plan(text: "我唔係唔食藥", signLanguage: .hksl, explicitNMMTags: [])
    XCTAssertEqual(doubleNeg.status6, .asserted)
    XCTAssertTrue(doubleNeg.doubleNegationResolved)

    // 3. NOT_YET -> clause-final 未 + backward head tilt, NO headshake
    let notYet = await planner.plan(text: "現時仲未截止", signLanguage: .hksl, explicitNMMTags: [])
    XCTAssertEqual(notYet.status6, .notYet)
    XCTAssertEqual(notYet.glossTokens.last, "未")
    XCTAssertTrue(notYet.nmmControls.negBackwardTilt)
    XCTAssertFalse(notYet.nmmControls.useHeadshake)
    XCTAssertEqual(notYet.discourseState128[2], 1.0)
    XCTAssertEqual(notYet.discourseState128[15], 1.0)

    // 4. Cantonese sentence-final polar question "你食咗飯未？" -> UNSPECIFIED + polar brow raise
    let polarQ = await planner.plan(text: "你食咗飯未？", signLanguage: .hksl, explicitNMMTags: [])
    XCTAssertEqual(polarQ.status6, .unspecified)
    XCTAssertTrue(polarQ.nmmControls.polarBrowRaise)
    XCTAssertEqual(polarQ.discourseState128[4], 1.0)
    XCTAssertEqual(polarQ.discourseState128[12], 1.0)

    // 5. NEGATED ("冇") -> clause-final 唔 + backward head tilt, NO headshake
    let negated = await planner.plan(text: "我今日冇去公園", signLanguage: .hksl, explicitNMMTags: [])
    XCTAssertEqual(negated.status6, .negated)
    XCTAssertEqual(negated.glossTokens.last, "唔")
    XCTAssertTrue(negated.nmmControls.negBackwardTilt)
    XCTAssertFalse(negated.nmmControls.useHeadshake)
    XCTAssertEqual(negated.discourseState128[1], 1.0)

    // 6. PROHIBITED ("唔准") -> clause-final 不可以 + backward head tilt, NO headshake
    let prohibited = await planner.plan(text: "呢度唔准吸煙", signLanguage: .hksl, explicitNMMTags: [])
    XCTAssertEqual(prohibited.status6, .prohibited)
    XCTAssertEqual(prohibited.glossTokens.last, "不可以")
    XCTAssertTrue(prohibited.nmmControls.negBackwardTilt)
    XCTAssertFalse(prohibited.nmmControls.useHeadshake)
    XCTAssertEqual(prohibited.discourseState128[3], 1.0)

    // 7. NOT_REQUIRED ("唔使") -> clause-final 唔使 + backward head tilt, NO headshake
    let notReq = await planner.plan(text: "長者唔使排隊", signLanguage: .hksl, explicitNMMTags: [])
    XCTAssertEqual(notReq.status6, .notRequired)
    XCTAssertEqual(notReq.glossTokens.last, "唔使")
    XCTAssertTrue(notReq.nmmControls.negBackwardTilt)
    XCTAssertFalse(notReq.nmmControls.useHeadshake)
    XCTAssertEqual(notReq.discourseState128[5], 1.0)
  }

  func testOfflineLatentStatsSafetensorsAndRot6DOrthonormalization() throws {
    // Build a valid minimal safetensors payload with 112 mean + 112 std F32 values
    let headerObj: [String: Any] = [
      "latent_mean": ["dtype": "F32", "shape": [112], "data_offsets": [0, 448]],
      "latent_std": ["dtype": "F32", "shape": [112], "data_offsets": [448, 896]],
    ]
    let headerBytes = try JSONSerialization.data(withJSONObject: headerObj, options: [.sortedKeys])
    var payload = Data()
    var hdrLen = UInt64(headerBytes.count).littleEndian
    payload.append(Data(bytes: &hdrLen, count: 8))
    payload.append(headerBytes)
    for i in 0..<112 {
      let v = Float(i) * 0.01
      var bits = v.bitPattern.littleEndian
      payload.append(Data(bytes: &bits, count: 4))
    }
    for i in 0..<112 {
      let v = Float(1.0 + Double(i) * 0.005)
      var bits = v.bitPattern.littleEndian
      payload.append(Data(bytes: &bits, count: 4))
    }

    let stats = try OfflineLatentStats.parse(data: payload)
    XCTAssertTrue(stats.isValid)
    XCTAssertEqual(stats.latentMean[10], 0.10, accuracy: 1e-5)
    XCTAssertEqual(stats.latentStd[10], 1.05, accuracy: 1e-5)

    // Orthonormalization of large unnormalized neural 6D vectors produces exact unit SO(3) in [-1, 1]
    let (ortho, ok) = OfflineMotionSynthesizer.orthonormalizeRotation6D(
      SIMD3<Double>(40.8, -1.2, 0.5),
      SIMD3<Double>(0.3, 18.4, -2.1)
    )
    XCTAssertTrue(ok)
    let mat = try ortho.matrix()
    XCTAssertEqual(simd_length(mat.columns.0), 1.0, accuracy: 1e-6)
    XCTAssertEqual(simd_length(mat.columns.1), 1.0, accuracy: 1e-6)
    XCTAssertEqual(simd_dot(mat.columns.0, mat.columns.1), 0.0, accuracy: 1e-6)

    // Degenerate zero vector safely falls back to identity
    let (fallback, badOk) = OfflineMotionSynthesizer.orthonormalizeRotation6D(.zero, .zero)
    XCTAssertFalse(badOk)
    XCTAssertEqual(fallback, .identity)
  }

  func testStudioMicroMotionPreservesActiveSigningARKitBlendshapes() {
    let fullFaceMask = OfflineMotionSynthesizer.fullFaceMask52
    // During active signing with observed blink channels, synthetic blink MUST NOT override ARKit value.
    let activeObserved = StudioMicroMotion.resolvedBlinkWeight(
      observedValue: 0.12,
      faceMask: fullFaceMask,
      isActivelySigning: true,
      elapsed: 3.30
    )
    XCTAssertEqual(activeObserved, 0.12, accuracy: 1e-6)

    // At peak natural blink time (~3.28s in the 3.4s first interval), unobserved blink emits smooth blink > 0.5.
    let syntheticPeak = StudioMicroMotion.resolvedBlinkWeight(
      observedValue: 0.0,
      faceMask: 0,
      isActivelySigning: true,
      elapsed: 3.28
    )
    XCTAssertGreaterThan(syntheticPeak, 0.5)

    // Breathing pitch is strictly 0 when idleBlend == 0 (active signing).
    XCTAssertEqual(StudioMicroMotion.idleBreathingPitchRad(at: 1.1, idleBlend: 0.0), 0.0)
    XCTAssertNotEqual(StudioMicroMotion.idleBreathingPitchRad(at: 1.1, idleBlend: 1.0), 0.0)

    // Light and Dark studio profiles are both calibrated and distinct.
    XCTAssertNotEqual(StudioLightingProfile.obsidianDark, StudioLightingProfile.daylightLight)
    XCTAssertGreaterThan(StudioLightingProfile.obsidianDark.rimIntensity, 1000)
  }

  // MARK: - Helpers

  private func createSealedTestBundle(at dir: URL, schema: String) throws {
    let fm = FileManager.default
    let plannerDir = dir.appendingPathComponent("planner", isDirectory: true)
    try fm.createDirectory(at: plannerDir, withIntermediateDirectories: true)

    let files: [(String, Data)] = [
      ("planner/model_int4.safetensors", Data("mock-int4-planner-weights".utf8)),
      ("planner/quantization_config.json", Data(#"{"schema":"opendeaf.int4.symmetric_groupwise.v1"}"#.utf8)),
      ("planner/config.json", Data(#"{"hidden_size":1024}"#.utf8)),
      ("motion_cfm_fp16.safetensors", Data("mock-cfm-fp16-weights".utf8)),
      ("motion_vae_fp16.safetensors", Data("mock-vae-fp16-weights".utf8)),
      ("latent_stats.safetensors", Data("mock-latent-stats-fp32".utf8)),
    ]

    for (rel, data) in files {
      let target = dir.appendingPathComponent(rel)
      try data.write(to: target)
    }

    let manifestJSON = """
    {
      "schema": "\(schema)",
      "model_name": "OpenDeaf1-0.8B",
      "offline_100pct": true,
      "components": {
        "planner": {
          "dir": "planner",
          "weights_file": "planner/model_int4.safetensors",
          "quantization_config": "planner/quantization_config.json",
          "config_file": "planner/config.json",
          "tokenizer_files": [],
          "strip_visual": true,
          "lora_merged": true,
          "lora_sha256": null
        },
        "motion_cfm": {
          "weights_file": "motion_cfm_fp16.safetensors",
          "config_file": "cfm_config.json",
          "dtype": "float16"
        },
        "motion_vae": {
          "weights_file": "motion_vae_fp16.safetensors",
          "config_file": "vae_config.json",
          "dtype": "float16"
        },
        "latent_stats": {
          "weights_file": "latent_stats.safetensors",
          "dtype": "float32"
        },
        "lexicon": {
          "bank_file": null
        }
      },
      "disk_budget": {
        "planner_int4_mb": 460.0,
        "cfm_fp16_mb": 63.0,
        "vae_fp16_mb": 19.0,
        "lexicon_mb": 16.4,
        "budget_target_mb": 590.0,
        "total_bundle_mb": 558.4,
        "within_budget": true
      }
    }
    """
    try Data(manifestJSON.utf8).write(to: dir.appendingPathComponent("bundle_manifest.json"))

    let allRelPaths = (files.map(\.0) + ["bundle_manifest.json"]).sorted()
    var shaLines = [String]()
    for rel in allRelPaths {
      let digest = try OfflineBundleManager.sha256Hex(of: dir.appendingPathComponent(rel))
      shaLines.append("\(digest)  \(rel)")
    }
    try Data((shaLines.joined(separator: "\n") + "\n").utf8)
      .write(to: dir.appendingPathComponent("MANIFEST.sha256"))
  }
}

// MARK: - URLProtocol Stub for DocTranslateClient Tests

private final class DocAPIStubProtocol: URLProtocol {
  static var lastPath: String?
  static var lastContentType: String?
  static var lastBodyString: String?

  static func reset() {
    lastPath = nil
    lastContentType = nil
    lastBodyString = nil
  }

  override class func canInit(with request: URLRequest) -> Bool { true }
  override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

  override func startLoading() {
    let url = request.url ?? URL(string: "http://127.0.0.1:8731")!
    Self.lastPath = url.path
    Self.lastContentType = request.value(forHTTPHeaderField: "Content-Type")
    if let body = readBody(from: request) {
      Self.lastBodyString = String(data: body, encoding: .utf8)
    }

    let payload: String
    switch url.path {
    case "/api/v3/doc/health":
      payload = """
      {"status":"ok","package":"opendeaf_doc_translator","supported_formats":["txt","md","html","docx","pdf"],"license_firewall":"apache-2.0-clean-room"}
      """
    case "/api/v3/doc/translate":
      payload = stubResponseJSON(format: "markdown")
    case "/api/v3/doc/upload":
      payload = stubResponseJSON(format: "pdf")
    default:
      payload = #"{"detail":"Not Found"}"#
    }

    let statusCode = (url.path.hasPrefix("/api/v3/doc/")) ? 200 : 404
    let response = HTTPURLResponse(
      url: url,
      statusCode: statusCode,
      httpVersion: "HTTP/1.1",
      headerFields: ["Content-Type": "application/json"]
    )!
    client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
    client?.urlProtocol(self, didLoad: Data(payload.utf8))
    client?.urlProtocolDidFinishLoading(self)
  }

  override func stopLoading() {}

  private func readBody(from request: URLRequest) -> Data? {
    if let body = request.httpBody { return body }
    guard let stream = request.httpBodyStream else { return nil }
    stream.open()
    defer { stream.close() }
    var data = Data()
    let bufferSize = 4096
    let buffer = UnsafeMutablePointer<UInt8>.allocate(capacity: bufferSize)
    defer { buffer.deallocate() }
    while stream.hasBytesAvailable {
      let count = stream.read(buffer, maxLength: bufferSize)
      if count > 0 { data.append(buffer, count: count) } else { break }
    }
    return data
  }

  private func stubResponseJSON(format: String) -> String {
    """
    {
      "document_id": "doc_stub_1",
      "source_sha256": "1111111111111111111111111111111111111111111111111111111111111111",
      "source_format": "\(format)",
      "ingestor_backend": "stdlib",
      "sign_language": "hksl",
      "domain": "civic_gov",
      "block_count": 1,
      "pii_span_count": 0,
      "redacted_excerpt": "長者唔使排隊。",
      "tier_used": "tier2_pro_doc",
      "initial_tier": "tier2_pro_doc",
      "escalated_from": null,
      "escalation_reason": null,
      "latency_ms": 5.2,
      "clauses": [
        {
          "clause_id": "c_001",
          "block_id": "b_001",
          "parent_clause_id": null,
          "nesting_depth": 0,
          "epoch_id": 0,
          "discontinuity_before": false,
          "relation": "ROOT",
          "source_span": {"lo": 0, "hi": 6},
          "text": "長者唔使排隊",
          "status6": "NOT_REQUIRED",
          "nmm_controls": {
            "sign_language": "hksl",
            "use_headshake": false,
            "neg_backward_tilt": true,
            "polar_brow_raise": false,
            "wh_brow_raise_gaze": false,
            "conditional_brow_forward": false,
            "topic_brow_raise": false,
            "role_shift_target": null
          },
          "quantities": [],
          "loci_assignments": [],
          "directional_arcs": [],
          "gloss_tokens": ["長者", "排隊", "唔使"],
          "confidence": 0.99,
          "stream_payload": {
            "type": "synthesize",
            "text": "長者唔使排隊",
            "sign_language": "hksl",
            "nmm_tags": [],
            "capabilities": ["provenance_v1", "clause_plan_v1", "incremental_commits_v1", "civic_receipt_v1"],
            "is_high_stakes": true,
            "plan": [
              {
                "text": "長者唔使排隊",
                "nmm_tags": [],
                "char_start": 0,
                "char_end": 6,
                "source_span_id": "doc_stub_1:c_001:0-6",
                "is_high_stakes": true
              }
            ]
          }
        }
      ],
      "quantities": [],
      "verification": {
        "passed": true,
        "checked_rules": ["V1", "V2", "V3", "V4", "V5", "V6"],
        "rules": {},
        "violations": []
      },
      "abstain": false,
      "abstain_reason": null,
      "abstain_reasons": [],
      "is_high_stakes": true,
      "frames_emitted_allowed": true,
      "gate_action": "emit",
      "wire_event": {"type": "plan_verified", "action": "emit", "clauses": 1}
    }
    """
  }
}
