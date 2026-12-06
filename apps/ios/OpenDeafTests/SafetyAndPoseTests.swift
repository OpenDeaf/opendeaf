import XCTest
import simd

@testable import OpenDeaf

final class SafetyAndPoseTests: XCTestCase {
  func testDosageAndFinancialTerms() {
    for text in [
      "Give him ten units of Humalog", "Give him ten milligrams of cetirizine",
      "Give him Humalog 10U with dinner",
      "畀佢十六個單位", "給他二十四毫克", "twenty-four units", "１０ units", "sixteen units", "HK$ 100", "200 USD",
      "call 999",
    ] {
      XCTAssertTrue(SafetyGuardrail.isHighStakes(text), text)
      let result = SafetyGuardrail.evaluateSourceAndCaptionEligibility(
        text: text, caption: "好", signLanguage: .hksl)
      XCTAssertEqual(tier(result, resolved: false), .blockedHighStakes, text)
    }
  }
  private func tier(_ e: SafetyEligibility, resolved: Bool = true) -> PlaybackTier {
    SafetyGuardrail.selectPlaybackTier(
      isHighStakes: false, planResolved: resolved, eligibility: e,
      personalClip: StarterClips.yes, neuralClip: StarterClips.hello,
      composedPreview: StarterClips.drinkWater)
  }
  func testUnverifiedSourceOrCaptionBlocksEveryClip() {
    for text in ["Give him a dropper of Zyrtec", "Pull the red lever before dinner"] {
      for pair in [(text, "好"), ("好", text)] {
        let e = SafetyGuardrail.evaluateSourceAndCaptionEligibility(
          text: pair.0, caption: pair.1, signLanguage: .hksl)
        XCTAssertFalse(e.isEverydaySafe)
        XCTAssertEqual(tier(e), .captionOnly)
        XCTAssertEqual(tier(e, resolved: false), .verifying)
      }
    }
    let e = SafetyGuardrail.evaluateNeuralSlgEligibility(text: "屋企食飯", signLanguage: .hksl)
    XCTAssertTrue(e.eligible)
    XCTAssertEqual(tier(e), .personalClip)
    XCTAssertTrue(
      SafetyGuardrail.evaluateSourceAndCaptionEligibility(
        text: "hello", caption: "好", llmSuggestion: "10U", signLanguage: .hksl
      ).isHighStakes)
  }
  func testNegationLimitsAndLanguage() {
    for text in ["好唔好", "唔該", "唔好意思", "你食咗飯未"] {
      XCTAssertFalse(
        SafetyGuardrail.evaluateNeuralSlgEligibility(text: text, signLanguage: .hksl).isHighStakes,
        text)
    }
    for text in ["唔好落樓", "Don’t drink water", "must eat dinner"] {
      XCTAssertTrue(
        SafetyGuardrail.evaluateNeuralSlgEligibility(text: text, signLanguage: .hksl).isHighStakes,
        text)
    }
    XCTAssertTrue(
      SafetyGuardrail.evaluateNeuralSlgEligibility(
        text: "hello", signLanguage: .asl, nmmTags: ["[HEADSHAKE_NEG]"]
      ).isHighStakes)
    XCTAssertEqual(
      SafetyGuardrail.evaluateNeuralSlgEligibility(text: "hello", signLanguage: .family).status,
      "unsupported_language")
    XCTAssertEqual(
      SafetyGuardrail.evaluateNeuralSlgEligibility(
        text: String(repeating: "hello ", count: 49), signLanguage: .asl
      ).status, "input_too_long")
    XCTAssertEqual(
      SafetyGuardrail.evaluateNeuralSlgEligibility(
        text: String(repeating: "飯", count: 32), signLanguage: .hksl
      ).status, "input_too_long")
  }
  func testGenerationsRejectABASettlementAndCachedClip() {
    let first = PlanGeneration(key: "A", gen: 1)
    let b = first.next(key: "B")
    let second = b.next(key: "A")
    let oldPlan = SettledPlanState(generation: first, offline: false)
    let oldNeural = NeuralClipState(generation: first, clip: StarterClips.hello)
    XCTAssertEqual(first.key, second.key)
    XCTAssertFalse(oldPlan.matches(second))
    XCTAssertNil(oldNeural.clip(for: second))
    XCTAssertTrue(oldPlan.matches(first))
    XCTAssertNotNil(oldNeural.clip(for: first))
  }
  func testStarterMotionAndInterpolation() throws {
    let clips = [
      StarterClips.hello, StarterClips.eatDinner, StarterClips.drinkWater, StarterClips.downstairs,
      StarterClips.yes,
    ]
    XCTAssertEqual(Set(clips.map(\.id)).count, 5)
    for clip in clips {
      XCTAssertEqual(clip.fps, 24)
      XCTAssertGreaterThan(clip.frames.count, 24)
      XCTAssertNotEqual(clip.frames.first?.features, clip.frames[19].features)
      for i in stride(from: 0.0, to: clip.durationSeconds * 1000, by: 57.5) {
        let frame = try XCTUnwrap(CanonicalPoseMath.interpolatePose(clip: clip, timeMs: i))
        XCTAssertEqual(frame.features.count, 356)
        XCTAssertTrue(frame.features.allSatisfy(\.isFinite))
        let pose = try XCTUnwrap(CanonicalPoseMath.rigPose(frame: frame, clip: clip))
        XCTAssertEqual(pose.body.count, 13)
        XCTAssertEqual(pose.left?.count, 21)
        XCTAssertEqual(pose.right?.count, 21)
        XCTAssertEqual(simd_length(pose.head.vector), 1, accuracy: 0.0001)
      }
    }
  }
  func testMissingHandStepAndGeometricFace() throws {
    var clip = StarterClips.hello
    let a = clip.frames[8]
    var b = a
    b.hasLeftHand = false
    b.hasArkitFace = false
    b.features.replaceSubrange(78..<180, with: repeatElement(Float.zero, count: 102))
    b.features[352] = 0.4
    clip.frames = [a, b]
    let early = try XCTUnwrap(CanonicalPoseMath.interpolatePose(clip: clip, timeMs: 10))
    XCTAssertTrue(early.hasLeftHand)
    XCTAssertEqual(early.features[78..<180], a.features[78..<180])
    let late = try XCTUnwrap(CanonicalPoseMath.interpolatePose(clip: clip, timeMs: 31))
    let pose = try XCTUnwrap(CanonicalPoseMath.rigPose(frame: late, clip: clip))
    XCTAssertNil(pose.left)
    XCTAssertGreaterThan(pose.face.mouthOpen, 0.3)
  }
}

private final class BridgeFixture: URLProtocol {
  static var slgHasArkitFaceMode: String = "absent"  // "absent" | "true" | "false"
  static var slgNonZeroFace: Bool = false
  static var recordedSlgTexts: [String] = []
  static var recordedSlgMaxSteps: [Int] = []
  static var slgDelayNs: UInt64 = 0

  override class func canInit(with request: URLRequest) -> Bool { true }
  override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

  override func startLoading() {
    guard let url = request.url else { return }
    let plan: [String: Any] = [
      "caption": "hello", "llm_suggestion": "hi", "sign_language": "asl", "written_script": "en",
      "gloss_sequence": ["HELLO"], "nmm_tags": [], "matched_phrase_ids": ["p1"],
      "fingerspelling_spans": [["text": "Sam", "start": 6, "end": 9]], "backend": "device",
      "is_high_stakes": false,
    ]
    var response: [String: Any]
    switch url.path {
    case "/api/health":
      response = [
        "status": "ok", "neural_backend": "opendeaf-bilm",
        "neural_supported_sign_languages": ["asl", "hksl"],
        "neural_max_text_tokens": 47, "neural_max_slt_frames": 600,
      ]
    case "/api/plan-sign": response = plan
    case "/api/neural-slg":
      var reqLang = "asl"
      var reqScript = "en"
      let bodyData: Data? = request.httpBody ?? {
        guard let stream = request.httpBodyStream else { return nil }
        stream.open()
        defer { stream.close() }
        var data = Data()
        var buf = [UInt8](repeating: 0, count: 4096)
        while stream.hasBytesAvailable {
          let n = stream.read(&buf, maxLength: buf.count)
          if n > 0 { data.append(buf, count: n) } else { break }
        }
        return data.isEmpty ? nil : data
      }()
      if let body = bodyData,
        let obj = try? JSONSerialization.jsonObject(with: body) as? [String: Any]
      {
        if let t = obj["text"] as? String { Self.recordedSlgTexts.append(t) }
        if let s = obj["max_sign_steps"] as? Int { Self.recordedSlgMaxSteps.append(s) }
        if let l = obj["sign_language"] as? String { reqLang = l }
        if let sc = obj["written_script"] as? String { reqScript = sc }
      }
      var row = Array(repeating: Float(0), count: 356)
      if Self.slgNonZeroFace { row[294 + 24] = 0.75 }
      response = [
        "status": "ok", "is_high_stakes": false, "fps": 24, "generated_ticks": 1,
        "sign_language": reqLang, "written_script": reqScript, "frames": [row],
      ]
      if Self.slgHasArkitFaceMode == "true" {
        response["has_arkit_face"] = true
      } else if Self.slgHasArkitFaceMode == "false" {
        response["has_arkit_face"] = false
      }
    case "/api/neural-slt":
      response = [
        "status": "ok", "text": "hello", "confidence": 0.9, "is_high_stakes": false,
        "requires_signer_confirmation": true,
      ]
    case "/api/chat": response = ["text": "hi", "suggested_sign_plan": plan]
    default:
      client?.urlProtocol(self, didFailWithError: URLError(.unsupportedURL))
      return
    }
    do {
      let data = try JSONSerialization.data(withJSONObject: response)
      let http = HTTPURLResponse(
        url: url, statusCode: 200, httpVersion: "HTTP/1.1", headerFields: nil)!
      client?.urlProtocol(self, didReceive: http, cacheStoragePolicy: .notAllowed)
      client?.urlProtocol(self, didLoad: data)
      client?.urlProtocolDidFinishLoading(self)
    } catch { client?.urlProtocol(self, didFailWithError: error) }
  }
  override func stopLoading() {}
}

extension SafetyAndPoseTests {
  func testBridgeResponseMappingsAndRequiredConfirmation() async throws {
    let config = URLSessionConfiguration.ephemeral
    config.protocolClasses = [BridgeFixture.self]
    let session = URLSession(configuration: config)
    defer { session.invalidateAndCancel() }
    let bridge = BridgeClient(session: session)
    let server = "http://bridge.invalid"
    let h = await bridge.fetchHealth(serverURL: server)
    XCTAssertTrue(h.reachable)
    XCTAssertTrue(h.neuralAvailable)
    XCTAssertNotNil(h.latencyMs)
    let p = try await bridge.planSign(
      serverURL: server,
      request: .init(text: "hello", signLanguage: .asl, spokenLanguage: .en, writtenScript: .en))
    XCTAssertEqual(p.fingerspellingSpans, ["Sam"])
    XCTAssertEqual(p.matchedPhraseIds, ["p1"])
    let slg = try await bridge.generateNeuralSlg(
      serverURL: server, text: "hello", signLanguage: .asl, writtenScript: .en, nmmTags: [])
    let frame = try XCTUnwrap(slg.clip?.frames.first)
    XCTAssertEqual(frame.features.count, 356)
    XCTAssertFalse(frame.hasArkitFace)
    let slt = try await bridge.translateNeuralSlt(
      serverURL: server, features: [frame.features], signLanguage: .asl, writtenScript: .en,
      hasArkitFace: false)
    XCTAssertEqual(slt.text, "hello")
    do {
      _ = try await bridge.chat(
        serverURL: server, text: slt.text, confirmedBySigner: false, signLanguage: .asl,
        spokenLanguage: .en, writtenScript: .en)
      XCTFail("Unconfirmed transcript was forwarded")
    } catch { XCTAssertEqual((error as NSError).code, CocoaError.userCancelled.rawValue) }
    let reply = try await bridge.chat(
      serverURL: server, text: slt.text, confirmedBySigner: true, signLanguage: .asl,
      spokenLanguage: .en, writtenScript: .en)
    XCTAssertEqual(reply.suggestedPlan?.llmSuggestion, "hi")
  }

  func testCoArticulationAndBiomechanicalRefinement() throws {
    let composed = MotionRefiner.composeWithCoArticulation(
      [StarterClips.hello, StarterClips.drinkWater],
      bridgeFrames: 7,
      id: "coart-test",
      signLanguage: "hksl",
      writtenScript: "zh-Hant-HK")
    XCTAssertEqual(
      composed.frames.count,
      StarterClips.hello.frames.count + StarterClips.drinkWater.frames.count + 7)
    XCTAssertEqual(composed.id, "coart-test")
    XCTAssertEqual(composed.signLanguage, "hksl")
    XCTAssertTrue(composed.frames.allSatisfy { $0.features.count == 356 && $0.features.allSatisfy(\.isFinite) })

    // Verify minimum-jerk easing endpoints & monotonic shoulder-to-elbow distances.
    XCTAssertEqual(MotionRefiner.minimumJerk(0), 0, accuracy: 1e-6)
    XCTAssertEqual(MotionRefiner.minimumJerk(1), 1, accuracy: 1e-6)
    XCTAssertLessThan(MotionRefiner.minimumJerk(0.25), MotionRefiner.minimumJerk(0.75))

    // Construct an extreme noisy pose where the wrist clips inside the chest and arm stretches too far.
    var body = [PosePoint](repeating: .zero, count: 13)
    body[6] = PosePoint(0.5, 0, 0)
    body[7] = PosePoint(-0.5, 0, 0)
    body[8] = PosePoint(1.9, 1.5, -1.2)
    body[9] = PosePoint(-0.9, -0.4, 0)
    body[10] = PosePoint(0.05, -0.25, -0.05)  // deep inside chest box
    body[11] = PosePoint(-1.8, -0.2, 0.2)     // hyper-extended reach
    body[12] = PosePoint(0, -1.06, -0.04)

    let tinyLeftHand = [body[10]] + (1...20).map { i in
      body[10] + PosePoint(0, 0.002 * Float(i), 0.001)
    }
    let noisy = RigPoseSwift(
      body: body, left: tinyLeftHand, right: nil,
      head: simd_quatf(angle: 0, axis: PosePoint(0, 1, 0)),
      face: FaceExpressionSwift(brow: .zero, eye: .init(1, 1), mouthWidth: 1, mouthOpen: 0, mouthTilt: 0))

    let refined = MotionRefiner.enforceBiomechanics(noisy)
    XCTAssertEqual(refined.body.count, 13)
    XCTAssertTrue(refined.body.allSatisfy { simd_length_squared($0).isFinite })
    // Chest collision clearance pushes wrist forward out of chest cavity.
    XCTAssertGreaterThanOrEqual(refined.body[10].z, 0.15)
    // Right arm projection enforces anatomical reach limit (<= 1.70 * shoulderWidth).
    XCTAssertLessThanOrEqual(simd_length(refined.body[11] - refined.body[7]), 1.71)
    // Clamped bone lengths stay within biomechanical envelope.
    XCTAssertGreaterThanOrEqual(simd_length(refined.body[8] - refined.body[6]), 0.41)
    XCTAssertLessThanOrEqual(simd_length(refined.body[8] - refined.body[6]), 0.89)
    XCTAssertLessThanOrEqual(simd_length(refined.body[10] - refined.body[8]), 0.83)
    // Tiny neural hand span was normalized to readable human scale without NaNs.
    let refinedHand = try XCTUnwrap(refined.left)
    let span = refinedHand.dropFirst().map { simd_length($0 - refinedHand[0]) }.max() ?? 0
    XCTAssertGreaterThan(span, 0.25)
  }

  func testBodyVolumeClearanceHeadClampAndVrmArmLengthMatching() throws {
    var body = [PosePoint](repeating: .zero, count: 13)
    body[6] = PosePoint(0.5, 0, 0)
    body[7] = PosePoint(-0.5, 0, 0)
    // Left wrist deep behind back (previously bypassed relZ > -0.65 guard!), right wrist inside head.
    body[8] = PosePoint(0.25, -0.35, -0.30)
    body[9] = PosePoint(-0.20, 0.20, -0.15)
    body[10] = PosePoint(0.05, -0.25, -1.20)  // extreme negative Z behind chest
    body[11] = PosePoint(-0.04, 0.52, -0.05)  // inside head volume

    // Left hand pointing backward into chest to test fingertip push-out.
    let backPointingLeft = [body[10]] + (1...20).map { i in
      body[10] + PosePoint(0, 0.01 * Float(i), -0.015 * Float(i))
    }
    // Extreme owl-neck head rotation (150° yaw + 110° pitch + 75° roll).
    let wildHead =
      simd_quatf(angle: 150 * .pi / 180, axis: PosePoint(0, 1, 0))
      * simd_quatf(angle: 110 * .pi / 180, axis: PosePoint(1, 0, 0))
      * simd_quatf(angle: 75 * .pi / 180, axis: PosePoint(0, 0, 1))

    let vrmLengths = MotionRefiner.ArmLengths(
      leftUpper: 0.78, leftLower: 0.72, rightUpper: 0.78, rightLower: 0.72)

    let noisy = RigPoseSwift(
      body: body, left: backPointingLeft, right: nil,
      head: wildHead,
      face: FaceExpressionSwift(brow: .zero, eye: .init(1, 1), mouthWidth: 1, mouthOpen: 0, mouthTilt: 0))

    let refined = MotionRefiner.enforceBiomechanics(noisy, armLengths: vrmLengths)
    // Deep negative-Z wrist is projected cleanly in front of chest.
    XCTAssertGreaterThanOrEqual(refined.body[10].z, 0.35)
    // Wrist inside head is pushed cleanly in front of face.
    XCTAssertGreaterThanOrEqual(refined.body[11].z, 0.35)
    // Exact VRM bone-length matching prevents VRM forearm overshoot into torso.
    XCTAssertEqual(simd_length(refined.body[8] - refined.body[6]), 0.78, accuracy: 0.02)
    XCTAssertEqual(simd_length(refined.body[10] - refined.body[8]), 0.72, accuracy: 0.02)
    // Fingertips are pushed out of chest cavity too.
    let refinedLeft = try XCTUnwrap(refined.left)
    for tip in refinedLeft {
      XCTAssertGreaterThan(tip.z, 0.15)
    }
    // Head rotation is clamped within human neck bounds (pitch <= 26°, yaw <= 42°, roll <= 18°).
    let m = simd_float3x3(refined.head)
    let pitch = asin(min(1, max(-1, -m.columns.2.y)))
    let yaw = atan2(m.columns.2.x, m.columns.2.z)
    let roll = atan2(m.columns.0.y, m.columns.1.y)
    XCTAssertLessThanOrEqual(abs(pitch), 26.5 * .pi / 180)
    XCTAssertLessThanOrEqual(abs(yaw), 42.5 * .pi / 180)
    XCTAssertLessThanOrEqual(abs(roll), 18.5 * .pi / 180)
  }

  func testHasArkitFacePropagationInBridgeClient() async throws {
    let config = URLSessionConfiguration.ephemeral
    config.protocolClasses = [BridgeFixture.self]
    let session = URLSession(configuration: config)
    defer {
      BridgeFixture.slgHasArkitFaceMode = "absent"
      BridgeFixture.slgNonZeroFace = false
      session.invalidateAndCancel()
    }
    let bridge = BridgeClient(session: session)
    let server = "http://bridge.invalid"

    // 1. Explicit true + all-zero neutral frame => hasArkitFace MUST be true
    BridgeFixture.slgHasArkitFaceMode = "true"
    BridgeFixture.slgNonZeroFace = false
    let resTrue = try await bridge.generateNeuralSlg(
      serverURL: server, text: "hello", signLanguage: .asl, writtenScript: .en, nmmTags: [])
    XCTAssertEqual(resTrue.clip?.frames.first?.hasArkitFace, true)

    // 2. Explicit false + non-zero ARKit values => explicit false ALWAYS wins
    BridgeFixture.slgHasArkitFaceMode = "false"
    BridgeFixture.slgNonZeroFace = true
    let resFalse = try await bridge.generateNeuralSlg(
      serverURL: server, text: "hello", signLanguage: .asl, writtenScript: .en, nmmTags: [])
    XCTAssertEqual(resFalse.clip?.frames.first?.hasArkitFace, false)

    // 3. Absent field (older server) => defaults to false
    BridgeFixture.slgHasArkitFaceMode = "absent"
    BridgeFixture.slgNonZeroFace = true
    let resAbsent = try await bridge.generateNeuralSlg(
      serverURL: server, text: "hello", signLanguage: .asl, writtenScript: .en, nmmTags: [])
    XCTAssertEqual(resAbsent.clip?.frames.first?.hasArkitFace, false)
  }

  func testMotionWireV3ControlsBindFrameAndForearmTwistMath() throws {
    let id = UUID(uuidString: "00112233-4455-4677-8899-aabbccddeeff")!
    let start = MotionWireV3.StartMessage(streamID: id, metadataRevision: 0, t0Us: 1_700_000_000_012_345)
    let startData = try MotionWireV3.encodeControlMessage(.start(start))
    let startJSON = try XCTUnwrap(String(data: startData, encoding: .utf8))
    XCTAssertTrue(startJSON.contains("00112233-4455-4677-8899-aabbccddeeff"))
    XCTAssertFalse(startJSON.contains("AABBCC"))
    XCTAssertEqual(try MotionWireV3.decodeControlMessage(startData), .start(start))

    // 2-key and 4-key LociMessage round-trips
    let loci2 = MotionWireV3.LociMessage(
      streamID: id, metadataRevision: 2,
      anchors: .init(locL: .init(0.28, 1.24, 0.42), locR: nil),
      sourceSpanIDs: ["pdf:wfa:p1:c1"])
    let loci2Data = try MotionWireV3.encodeControlMessage(.loci(loci2))
    let loci2Str = try XCTUnwrap(String(data: loci2Data, encoding: .utf8))
    XCTAssertFalse(loci2Str.contains("LOC_CENTER"))
    XCTAssertEqual(try MotionWireV3.decodeControlMessage(loci2Data), .loci(loci2))

    let loci4 = MotionWireV3.LociMessage(
      streamID: id, metadataRevision: 3,
      anchors: .init(
        locL: .init(0.28, 1.24, 0.42), locR: .init(-0.28, 1.24, 0.42),
        locCenter: .init(0, 1.24, 0.45), locTop: .init(0, 1.38, 0.42)),
      sourceSpanIDs: ["pdf:wfa:p1:c2"])
    let loci4Data = try MotionWireV3.encodeControlMessage(.loci(loci4))
    XCTAssertEqual(try MotionWireV3.decodeControlMessage(loci4Data), .loci(loci4))

    // Reject uppercase UUID, bool-as-int, and unexpected keys
    let upperUUID = #"{"type":"start","schema_id":"opendeaf.motion.v3","stream_id":"00112233-4455-4677-8899-AABBCCDDEEFF","metadata_revision":0,"rig_id":"opensign.vrm55.v1","rig_hash":"b879a2ad1a7405ee5ff22e4da811a7b67e0d48468c55419d5bceb7c95849e6de","fps":30,"t0_us":0}"#
    XCTAssertThrowsError(try MotionWireV3.decodeControlMessage(Data(upperUUID.utf8)))

    // 50/50 forearm twist split exact invariance: lower' * hand' == lower * hand
    let qLower = simd_quatf(angle: 1.1, axis: simd_normalize(SIMD3<Float>(0.2, -0.9, 0.3)))
    let qHand = simd_quatf(angle: .pi / 2, axis: SIMD3<Float>(1, 0, 0))
    let split = MotionWireV3.splitForearmTwist(lower: qLower, hand: qHand, alpha: 0.5)
    let orig = simd_normalize(qLower * qHand)
    let composed = simd_normalize(split.lower * split.hand)
    XCTAssertEqual(abs(simd_dot(orig.vector, composed.vector)), 1.0, accuracy: 1e-5)
    // Hand carries half the 90 deg twist (45 deg)
    let handAngleDeg = 2 * acos(min(1, abs(split.hand.real))) * 180 / .pi
    XCTAssertEqual(handAngleDeg, 45.0, accuracy: 0.05)

    // Dynamic 45° -> 36.87° thumb calibration (+8.1301°)
    let thumbCal = MotionWireV3.thumbCalibrationQuaternion(
      avatarThumbDir: SIMD3<Float>(sqrt(0.5), 0, sqrt(0.5)), isLeft: true)
    let calDeg = 2 * acos(min(1, abs(thumbCal.real))) * 180 / .pi
    XCTAssertEqual(calDeg, 8.1301, accuracy: 0.02)

    // Missing jaw fallback + tri-state contact decoding
    let jawQ = simd_quatf(angle: 0.24435, axis: SIMD3<Float>(1, 0, 0))
    let jawW = MotionWireV3.jawFallbackWeights(from: jawQ)
    XCTAssertEqual(jawW.jawOpen, 0.5, accuracy: 0.01)
    XCTAssertEqual(MotionWireV3.contactState(word: 0x2501, channel: 0), true)
    XCTAssertNil(MotionWireV3.contactState(word: 0x2501, channel: 1))
    XCTAssertEqual(MotionWireV3.contactState(word: 0x2501, channel: 2), false)
    XCTAssertEqual(MotionWireV3.contactState(word: 0x2501, channel: 5), false)
  }

  func testArmSpanScalingContinuousElbowPoleAndSmoothHandSpan() throws {
    let lens = MotionRefiner.ArmLengths(
      leftUpper: 0.78, leftLower: 0.72, rightUpper: 0.78, rightLower: 0.72)
    // Shoulder span invariance across 0.6, 1.0, 1.4
    for sw: Float in [0.6, 1.0, 1.4] {
      var body = [PosePoint](repeating: .zero, count: 13)
      body[6] = PosePoint(0.5 * sw, 0, 0)
      body[7] = PosePoint(-0.5 * sw, 0, 0)
      body[8] = PosePoint(0.55 * sw, -0.35 * sw, 0.08 * sw)
      body[9] = PosePoint(-0.55 * sw, -0.35 * sw, 0.08 * sw)
      body[10] = PosePoint(0.22 * sw, -0.22 * sw, 0.55 * sw)
      body[11] = PosePoint(-0.22 * sw, -0.22 * sw, 0.55 * sw)
      let pose = RigPoseSwift(
        body: body, left: nil, right: nil,
        head: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1),
        face: FaceExpressionSwift(brow: .zero, eye: .init(1, 1), mouthWidth: 1, mouthOpen: 0, mouthTilt: 0))
      let solved = MotionRefiner.enforceBiomechanics(pose, armLengths: lens)
      XCTAssertEqual(simd_length(solved.body[8] - solved.body[6]) / sw, 0.78, accuracy: 0.02)
      XCTAssertEqual(simd_length(solved.body[10] - solved.body[8]) / sw, 0.72, accuracy: 0.02)
      XCTAssertEqual(simd_length(solved.body[9] - solved.body[7]) / sw, 0.78, accuracy: 0.02)
      XCTAssertEqual(simd_length(solved.body[11] - solved.body[9]) / sw, 0.72, accuracy: 0.02)
    }

    // Continuous elbow-pole sweep across collision boundary (no sudden jump)
    var prevElbow: PosePoint?
    var maxElbowStep: Float = 0
    for step in 0...40 {
      let x: Float = 0.75 - Float(step) * 0.025
      var body = [PosePoint](repeating: .zero, count: 13)
      body[6] = PosePoint(0.5, 0, 0)
      body[7] = PosePoint(-0.5, 0, 0)
      body[8] = PosePoint(x, -0.35, 0.15)
      body[10] = PosePoint(x - 0.15, -0.25, 0.42)
      let pose = RigPoseSwift(
        body: body, left: nil, right: nil,
        head: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1),
        face: FaceExpressionSwift(brow: .zero, eye: .init(1, 1), mouthWidth: 1, mouthOpen: 0, mouthTilt: 0))
      let solved = MotionRefiner.enforceBiomechanics(pose, armLengths: lens)
      XCTAssertEqual(simd_length(solved.body[8] - solved.body[6]), 0.78, accuracy: 0.02)
      if let prev = prevElbow {
        maxElbowStep = max(maxElbowStep, simd_length(solved.body[8] - prev))
      }
      prevElbow = solved.body[8]
    }
    XCTAssertLessThan(maxElbowStep, 0.18)

    // Smooth hand-span sweep across 0.14*sw (no discontinuous jump)
    var prevSpan: Float?
    var maxSpanJump: Float = 0
    for i in 6...30 {
      let rawSpan = Float(i) * 0.01
      var body = [PosePoint](repeating: .zero, count: 13)
      body[6] = PosePoint(0.5, 0, 0)
      body[7] = PosePoint(-0.5, 0, 0)
      body[10] = PosePoint(0.35, -0.1, 0.55)
      var hand = [PosePoint](repeating: body[10], count: 21)
      hand[12] = body[10] + PosePoint(0, rawSpan, 0)
      let pose = RigPoseSwift(
        body: body, left: hand, right: nil,
        head: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1),
        face: FaceExpressionSwift(brow: .zero, eye: .init(1, 1), mouthWidth: 1, mouthOpen: 0, mouthTilt: 0))
      let solved = MotionRefiner.enforceBiomechanics(pose)
      let sHand = try XCTUnwrap(solved.left)
      let outSpan = sHand.dropFirst().map { simd_length($0 - sHand[0]) }.max() ?? 0
      if let prev = prevSpan { maxSpanJump = max(maxSpanJump, abs(outSpan - prev)) }
      prevSpan = outSpan
    }
    XCTAssertLessThan(maxSpanJump, 0.025)
  }

  @MainActor
  func testLongSentenceBudgetLosslessQueueAndMidClipBridging() async throws {
    // 1. Long-sentence tick budget exceeds 28 and scales to 120; oversized split preserves final negation
    XCTAssertEqual(AppViewModel.adaptiveSignSteps(for: "屋企食飯"), 12)
    XCTAssertGreaterThan(AppViewModel.adaptiveSignSteps(for: String(repeating: "我今日同屋企人去飲茶", count: 4)), 28)
    XCTAssertEqual(AppViewModel.adaptiveSignSteps(for: String(repeating: "今日天晴氣朗我哋一齊去公園行吓", count: 8)), 120)

    let huge = String(repeating: "我今日去社區中心幫屋企人交表格同拎資料，", count: 12) + "千祈唔好漏帶身份證。"
    let parts = AppViewModel.splitOversizedText(huge, maxEstimatedTokens: 90)
    XCTAssertGreaterThan(parts.count, 1)
    XCTAssertTrue(parts.last?.contains("千祈唔好漏帶身份證") == true)

    // 2. Mid-clip bridging at 40% samples interpolated pose & preserves incoming FPS/palm scales;
    //    natural completion anchors from the tail frame!
    let cur = StarterClips.hello
    var incoming = StarterClips.drinkWater
    incoming.fps = 30
    incoming.leftPalmScale = 0.29
    incoming.rightPalmScale = 0.31
    let expectedMid = try XCTUnwrap(
      CanonicalPoseMath.interpolatePose(clip: cur, timeMs: 0.4 * cur.durationSeconds * 1000))
    let bridgedMid = AppViewModel.bridgeClip(
      from: cur, atProgress: 0.4, naturalCompletion: false, to: incoming, bridgeFrames: 6)
    XCTAssertEqual(bridgedMid.frames.first?.features, expectedMid.features)
    XCTAssertEqual(bridgedMid.fps, 30)
    XCTAssertEqual(bridgedMid.leftPalmScale, 0.29, accuracy: 1e-6)
    XCTAssertEqual(bridgedMid.rightPalmScale, 0.31, accuracy: 1e-6)

    let bridgedTail = AppViewModel.bridgeClip(
      from: cur, atProgress: 1.0, naturalCompletion: true, to: incoming, bridgeFrames: 6)
    XCTAssertEqual(bridgedTail.frames.first?.features, cur.frames.last?.features)

    // 3. Lossless FIFO queue with fake bridge: 10 clauses play in order 1..10, backpressure pauses at 8,
    //    never skips at 92-99% progress, pause != completion, same-length ASR revision & double-stop safe!
    let config = URLSessionConfiguration.ephemeral
    config.protocolClasses = [BridgeFixture.self]
    let session = URLSession(configuration: config)
    defer {
      BridgeFixture.recordedSlgTexts.removeAll()
      BridgeFixture.recordedSlgMaxSteps.removeAll()
      session.invalidateAndCancel()
    }
    BridgeFixture.recordedSlgTexts.removeAll()
    BridgeFixture.recordedSlgMaxSteps.removeAll()

    let vm = AppViewModel(bridge: BridgeClient(session: session), autoScheduleInitialPlan: false)
    vm.updateServerURL("http://bridge.invalid")
    vm.unrestrictedLiveMode = true
    vm.updateText("")

    for idx in 1...10 {
      vm.enqueueCommittedClause("第\(idx)句")
    }
    await vm.waitForLiveWorkerTurn()
    // Clause #1 is playing, clauses #2..#9 are buffered (capacity 8), clause #10 waits in pendingClauses!
    XCTAssertEqual(vm.activeClauseSequence, 1)
    XCTAssertEqual(vm.readyQueueCount, 8)
    XCTAssertEqual(vm.pendingClauseCount, 1)
    XCTAssertEqual(vm.liveQueueState, .pausedAtCapacity)

    // Pause mid-clip at 0.95 progress: MUST NOT skip or pop clause #2!
    vm.playbackProgress = 0.95
    vm.isPlaying = false
    XCTAssertEqual(vm.activeClauseSequence, 1)
    XCTAssertEqual(vm.readyQueueCount, 8)

    // Resume and naturally complete all 10 clauses in strict FIFO order 1..10
    var playedOrder = [vm.activeClauseSequence ?? -1]
    vm.isPlaying = true
    for _ in 2...10 {
      vm.completeCurrentClipPlayback()
      await vm.waitForLiveWorkerTurn()
      playedOrder.append(vm.activeClauseSequence ?? -1)
    }
    XCTAssertEqual(playedOrder, Array(1...10))
    XCTAssertEqual(vm.readyQueueCount, 0)
    XCTAssertEqual(vm.pendingClauseCount, 0)

    // Same-length partial revision + double-stop flushes exactly once (revisable text never prematurely dispatched!)
    BridgeFixture.recordedSlgTexts.removeAll()
    vm.updateText("")
    vm.receiveLiveTranscript("去街市買菜", isFinal: false)
    vm.receiveLiveTranscript("去街市買魚", isFinal: false)  // same length, revised word before commit!
    XCTAssertEqual(vm.revisableLiveText, "去街市買魚")
    XCTAssertTrue(BridgeFixture.recordedSlgTexts.isEmpty)
    vm.receiveLiveTranscript("去街市買魚，番屋企", isFinal: true)
    vm.flushRemainingLiveTailOnce()  // explicit second stop must be a no-op
    await vm.waitForLiveWorkerTurn()
    XCTAssertFalse(BridgeFixture.recordedSlgTexts.contains("去街市買菜"))
    XCTAssertTrue(BridgeFixture.recordedSlgTexts.contains("去街市買魚，"))
    XCTAssertEqual(BridgeFixture.recordedSlgTexts.filter { $0 == "番屋企" }.count, 1)

    // Stale prior-session clause enqueue is rejected after language change
    let oldSession = vm.currentLiveSessionID
    vm.selectSignLanguage(.asl)
    XCTAssertNotEqual(vm.currentLiveSessionID, oldSession)
    BridgeFixture.recordedSlgTexts.removeAll()
    vm.enqueueCommittedClause("stale clause", sessionID: oldSession)
    await vm.waitForLiveWorkerTurn()
    XCTAssertTrue(BridgeFixture.recordedSlgTexts.isEmpty)
  }

  func testAnatomicalFingerRetargeterRejectsWild2DFingerNoise() throws {
    // Construct a degenerate noisy 2D DWPose left hand with 170° backward/sideways finger kinks.
    var pts = [SIMD3<Float>](repeating: .zero, count: 21)
    let wildOffsets: [(Int, SIMD3<Float>)] = [
      (1, SIMD3(0.04, -0.01, 0.04)), (2, SIMD3(-0.08, 0.09, -0.06)),
      (3, SIMD3(0.10, -0.07, 0.08)), (4, SIMD3(-0.09, 0.08, -0.05)),
      (5, SIMD3(0.09, 0.00, 0.03)), (6, SIMD3(-0.07, 0.10, 0.08)),   // wild backward bend
      (7, SIMD3(0.11, 0.05, -0.09)), (8, SIMD3(-0.08, -0.06, 0.09)), // 170° zig-zag flip
      (9, SIMD3(0.095, 0.00, 0.00)), (10, SIMD3(-0.06, 0.11, -0.08)),
      (11, SIMD3(0.09, -0.09, 0.07)), (12, SIMD3(-0.05, 0.09, -0.09)),
      (13, SIMD3(0.09, 0.00, -0.025)), (14, SIMD3(-0.07, 0.08, -0.10)),
      (15, SIMD3(0.08, -0.08, 0.06)), (16, SIMD3(-0.06, 0.07, -0.08)),
      (17, SIMD3(0.08, 0.00, -0.045)), (18, SIMD3(-0.05, 0.09, -0.09)),
      (19, SIMD3(0.07, -0.07, 0.05)), (20, SIMD3(-0.04, 0.08, -0.07)),
    ]
    for (idx, p) in wildOffsets { pts[idx] = p }

    let ident = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
    let deltas = MotionWireV3.extractAnatomicalFingerDeltas(
      points: pts, isLeft: true, handDelta: ident)
    XCTAssertEqual(deltas.count, 15)
    for idx in 25..<40 {
      let q = try XCTUnwrap(deltas[idx])
      XCTAssertTrue(q.vector.x.isFinite && q.vector.y.isFinite && q.vector.z.isFinite && q.vector.w.isFinite)
      // Every joint rotation must stay strictly inside physiological bounds (never > 105°!)
      let ang = 2 * acos(min(1, max(-1, abs(q.real))))
      XCTAssertLessThanOrEqual(ang, 1.85, "Finger wire index \(idx) exceeded physiological ROM: \(ang) rad")
    }
    // PIP & DIP joints (indices 29, 30, 32, 33, 35, 36, 38, 39) must rotate strictly on hinge axis Z (zero X/Y twist/splay!)
    for hingeIdx in [29, 30, 32, 33, 35, 36, 38, 39] {
      let q = try XCTUnwrap(deltas[hingeIdx])
      XCTAssertLessThan(abs(q.imag.x), 1e-4, "PIP/DIP wire index \(hingeIdx) leaked axial twist")
      XCTAssertLessThan(abs(q.imag.y), 1e-4, "PIP/DIP wire index \(hingeIdx) leaked lateral splay")
    }
  }
}
