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
    let response: [String: Any]
    switch url.path {
    case "/api/health":
      response = [
        "status": "ok", "neural_backend": "opendeaf-bilm",
        "neural_supported_sign_languages": ["asl"],
        "neural_max_text_tokens": 47, "neural_max_slt_frames": 600,
      ]
    case "/api/plan-sign": response = plan
    case "/api/neural-slg":
      response = [
        "status": "ok", "is_high_stakes": false, "fps": 24, "generated_ticks": 1,
        "sign_language": "asl", "written_script": "en", "frames": [Array(repeating: 0, count: 356)],
      ]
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
}
