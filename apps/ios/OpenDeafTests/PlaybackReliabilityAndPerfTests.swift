import Combine
import CryptoKit
import SwiftUI
import XCTest
@testable import OpenDeaf

@MainActor
final class PlaybackReliabilityAndPerfTests: XCTestCase {
  private func defaults() throws -> UserDefaults {
    let name = "OpenDeafPlayback.\(UUID().uuidString)"
    addTeardownBlock { UserDefaults.standard.removePersistentDomain(forName: name) }
    return try XCTUnwrap(UserDefaults(suiteName: name))
  }

  private func stage(frameCount: Int = 30, tail: AsyncStream<Void>? = nil) throws -> AppViewModel {
    let config = URLSessionConfiguration.ephemeral
    config.protocolClasses = [MotionStatusFixture.self]
    let session = URLSession(configuration: config)
    addTeardownBlock { session.invalidateAndCancel() }
    let id = UUID()
    let start = try MotionWireV3.encodeControlMessage(.start(.init(streamID: id, t0Us: 0)))
    let frames = (0..<frameCount).map { i in
      MotionWireV3.Frame(root: .init(Float(i) * 0.001, 0, 0), boneMask: 1)
    }
    let bytes = try MotionWireV3.encodeChunk(.init(streamID: id, firstFrameIndex: 0,
                                                  metadataRevision: 0, final: tail == nil, frames: frames))
    let last = try MotionWireV3.encodeChunk(.init(streamID: id, firstFrameIndex: UInt32(frameCount),
                                                 metadataRevision: 0, final: true, frames: [.init()]))
    let messages: [URLSessionWebSocketTask.Message] = [.string(String(decoding: start, as: UTF8.self)), .data(bytes)]
    let bridge = BridgeClient(session: session) { _, command in
      let socket = MotionFrames(messages)
      return MotionStream(command: command, send: { _ in }, receive: {
        if let message = try? await socket.receive() { return message }
        if let tail {
          for await _ in tail { return .data(last) }
        }
        throw URLError(.networkConnectionLost)
      }, close: {})
    }
    let prefs = try defaults()
    let manager = OfflineBundleManager(userDefaults: prefs, searchDirectories: [], autoScan: false)
    return AppViewModel(bridge: bridge, autoScheduleInitialPlan: false,
                        offlineBundleManager: manager, userDefaults: prefs)
  }

  func testNewSendRejectsLateProgressAndCompletionEvenForSameFrameCount() async throws {
    let vm = try stage()
    vm.submitPhrase("你好")
    await vm.waitForLiveWorkerTurn()
    let first = try XCTUnwrap(vm.activeMotionV3)
    vm.playbackReady(generation: first.generation)
    vm.playbackDisplayedEnd(generation: first.generation)
    XCTAssertEqual(vm.playbackProgress, 1)
    XCTAssertFalse(vm.isPlaying)

    vm.submitPhrase("玩玩具")
    await vm.waitForLiveWorkerTurn()
    let second = try XCTUnwrap(vm.activeMotionV3)
    XCTAssertEqual(vm.activeCaptionText, "玩玩具")
    XCTAssertEqual(first.frameCount, second.frameCount)
    XCTAssertFalse(first.ledger === second.ledger)
    XCTAssertNotEqual(first.generation, second.generation)
    vm.playbackDisplayedEnd(generation: second.generation) // no frame displayed yet
    vm.playbackReady(generation: second.generation)
    vm.playbackReady(generation: first.generation)
    vm.recordProgress(1, generation: first.generation)
    vm.playbackDisplayedEnd(generation: first.generation)
    vm.finishPlayback(generation: first.generation, reason: .interrupted)
    XCTAssertEqual(vm.playbackGeneration, second.generation)
    XCTAssertEqual(vm.playbackProgress, 0)
    XCTAssertNil(vm.playbackFinishReason)
    XCTAssertTrue(vm.isPlaying)
    var clock = StagePlaybackClock()
    clock.bind(first.generation)
    for _ in 0..<8 { clock.advance(dt: 1, speed: 1, duration: 0.1, playing: true) }
    XCTAssertTrue(clock.completed)
    clock.bind(second.generation)
    clock.advance(dt: 12, speed: 1, duration: Double(second.frameCount) / 30, playing: true)
    XCTAssertEqual(clock.time, 0)
    XCTAssertFalse(clock.completed)
    XCTAssertNotNil(second.ledger.frame(at: 0))
  }

  func testPlayAndRepeatedReplayKeepIdenticalFramesAndResetSession() async throws {
    let vm = try stage()
    vm.submitPhrase("玩玩具")
    await vm.waitForLiveWorkerTurn()
    let original = try XCTUnwrap(vm.activeMotionV3)
    vm.playbackReady(generation: original.generation)
    vm.playbackDisplayedEnd(generation: original.generation)
    XCTAssertTrue(original.ledger === vm.activeMotionV3?.ledger)
    XCTAssertEqual(vm.playbackFinishReason, .displayedEnd)
    var tokens: Set<UUID> = [original.generation]
    for attempt in 0..<10 {
      let previous = try XCTUnwrap(vm.playbackGeneration)
      switch attempt {
      case 0: vm.togglePlayback()
      case 1:
        vm.recordProgress(0.4, generation: previous)
        vm.replayCurrentClip()
      case 2:
        vm.togglePlayback()
        XCTAssertFalse(vm.isPlaying)
        vm.replayCurrentClip()
      case 3:
        vm.completeCurrentClipPlayback()
        vm.replayCurrentClip()
      case 4:
        vm.recordProgress(0.99, generation: previous)
        vm.togglePlayback()
        vm.togglePlayback()
      default: vm.replayCurrentClip()
      }
      let current = try XCTUnwrap(vm.activeMotionV3)
      XCTAssertTrue(tokens.insert(current.generation).inserted)
      XCTAssertTrue(current.ledger === original.ledger)
      XCTAssertEqual(vm.playbackGeneration, current.generation)
      XCTAssertEqual(vm.activeCaptionText, "玩玩具")
      vm.playbackReady(generation: current.generation)
      vm.playbackDisplayedEnd(generation: previous)
      XCTAssertEqual(vm.playbackProgress, 0)
      XCTAssertNil(vm.playbackFinishReason)
      XCTAssertTrue(vm.isPlaying)
    }
  }

  func testReplayWhileStreamingStillCommitsTailToSameLedger() async throws {
    let (stream, gate) = AsyncStream<Void>.makeStream()
    defer { gate.finish() }
    let vm = try stage(tail: stream)
    vm.submitPhrase("玩玩具")
    let deadline = ContinuousClock.now + .seconds(3)
    while !vm.hasPlayableMotion && ContinuousClock.now < deadline {
      try await Task.sleep(for: .milliseconds(5))
    }
    let partial = try XCTUnwrap(vm.activeMotionV3)
    XCTAssertFalse(partial.final)
    vm.replayCurrentClip()
    let token = try XCTUnwrap(vm.playbackGeneration)
    XCTAssertNotEqual(token, partial.generation)
    vm.playbackReady(generation: token)
    vm.playbackDisplayedEnd(generation: token)
    XCTAssertTrue(vm.isPlaying)
    gate.yield()
    await vm.waitForLiveWorkerTurn()
    let result = try XCTUnwrap(vm.activeMotionV3)
    XCTAssertTrue(partial.ledger === result.ledger)
    XCTAssertEqual(result.generation, token)
    XCTAssertTrue(result.final)
    XCTAssertEqual(result.frameCount, partial.frameCount + 1)
    vm.playbackDisplayedEnd(generation: token)
    XCTAssertEqual(vm.playbackFinishReason, .displayedEnd)
  }

  // The public app ships without a VRM. Build a small, original 55-joint
  // glTF rig with a triangular marker on its root. The stage must still load
  // it, check its manifest, bind the skeleton and display the stream.
  private func playbackRig() throws -> StageRig {
    let parents = MotionWireV3.parentIndices
    var nodes = [[String: Any]]()
    var bones = [String: [String: Int]]()
    for (i, bone) in RigCapabilityManifest.wireBones.enumerated() {
      bones[bone.rawValue] = ["node": i]
      let offsets = MotionWireV3.canonicalUpperRestOffsets
      let offset = i < offsets.count ? offsets[i] : SIMD3<Float>(0, -0.03, 0)
      var node: [String: Any] = ["name": bone.rawValue, "translation": [offset.x, offset.y, offset.z]]
      let children = parents.indices.filter { parents[$0] == i }
      if !children.isEmpty { node["children"] = children }
      if i == 0 { node["mesh"] = 0 }
      nodes.append(node)
    }
    let meta: [String: Any] = ["name": "Playback test", "authors": ["OpenDeaf"],
                               "licenseUrl": "https://vrm.dev/licenses/1.0/"]
    let vrm: [String: Any] = ["specVersion": "1.0", "meta": meta, "humanoid": ["humanBones": bones]]
    let vertices: [Float] = [-0.1, 0.2, 0, 0.1, 0.2, 0, 0, 0.4, 0]
    let data = vertices.withUnsafeBytes { Data($0) }
    let json: [String: Any] = [
      "asset": ["version": "2.0"], "scene": 0, "scenes": [["nodes": [0]]], "nodes": nodes,
      "extensionsUsed": ["VRMC_vrm"], "extensions": ["VRMC_vrm": vrm],
      "meshes": [["primitives": [["attributes": ["POSITION": 0]]]]],
      "accessors": [["bufferView": 0, "componentType": 5126, "type": "VEC3", "count": 3,
                     "min": [-0.1, 0.2, 0], "max": [0.1, 0.4, 0]]],
      "bufferViews": [["buffer": 0, "byteLength": data.count, "byteOffset": 0]],
      "buffers": [["byteLength": data.count]],
    ]
    var header = try JSONSerialization.data(withJSONObject: json, options: [.sortedKeys])
    while !header.count.isMultiple(of: 4) { header.append(0x20) }
    var bytes = Data()
    func word(_ value: UInt32) {
      var little = value.littleEndian
      bytes.append(Data(bytes: &little, count: 4))
    }
    word(0x46546C67)
    word(2)
    word(UInt32(28 + header.count + data.count))
    word(UInt32(header.count))
    word(0x4E4F534A)
    bytes.append(header)
    word(UInt32(data.count))
    word(0x004E4942)
    bytes.append(data)
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID()).vrm")
    try bytes.write(to: url)
    addTeardownBlock { try FileManager.default.removeItem(at: url) }
    let digest = SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
    return StageRig(url: url, manifest: RigCapabilityManifest(
      assetSHA256: digest, jawDriverMode: .articulated, destinationJawGainRad: 0.25,
      calibrationVersion: "playback-test", tongueOut: false, eyeLookMorphsAreResidual: false,
      pinchCalibrations: nil))
  }

  func testHostedRealityKitStageActuallyAdvancesOnSendPlayAndReplay() async throws {
    let vm = try stage(frameCount: 18)
    let scene = try XCTUnwrap(UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }.first)
    let window = UIWindow(windowScene: scene)
    let rig = try playbackRig()
    window.rootViewController = UIHostingController(
      rootView: SignStageView().environmentObject(vm).environment(\.stageRig, rig))
    window.isHidden = false
    defer { window.isHidden = true; window.rootViewController = nil }
    var samples = [Double]()
    let updates = vm.playbackMonitor.$progress.sink { samples.append($0) }
    defer { updates.cancel() }
    for action in 0..<4 {
      samples.removeAll()
      switch action {
      case 0, 1:
        vm.submitPhrase(action == 0 ? "你好" : "玩玩具")
        await vm.waitForLiveWorkerTurn()
      case 2: vm.togglePlayback()
      default:
        for _ in 0..<5 { vm.replayCurrentClip() }
      }
      XCTAssertEqual(vm.playbackProgress, 0)
      XCTAssertTrue(vm.isPlaying)
      let deadline = ContinuousClock.now + .seconds(15)
      while vm.isPlaying && ContinuousClock.now < deadline {
        try await Task.sleep(for: .milliseconds(20))
      }
      guard vm.playbackFinishReason == .displayedEnd else { return XCTFail("Stage failed on action \(action)") }
      XCTAssertEqual(vm.playbackProgress, 1)
      XCTAssertTrue(samples.contains { $0 > 0 && $0 < 0.25 })
      XCTAssertTrue(samples.contains { $0 > 0.75 && $0 < 1 })
    }
  }

  func testEmptyFinalPacketDoesNotMarkAClipComplete() async throws {
    let vm = try stage(frameCount: 0)
    vm.submitPhrase("玩玩具")
    await vm.waitForLiveWorkerTurn()
    XCTAssertFalse(vm.isPlaying)
    XCTAssertFalse(vm.hasPlayableMotion)
    XCTAssertNil(vm.activeMotionV3)
    XCTAssertNotEqual(vm.playbackFinishReason, .displayedEnd)
    XCTAssertEqual(vm.playbackProgress, 0)
  }

  func testMissingSignerReleasesClipAndAllowsNextPhrase() async throws {
    let vm = try stage()
    vm.selectOnDeviceEngine()
    vm.submitPhrase("hello")
    await vm.waitForLiveWorkerTurn()
    XCTAssertNotNil(vm.activeClip)
    let first = try XCTUnwrap(vm.playbackGeneration)
    vm.finishPlayback(generation: first, reason: .vrmFailure)
    XCTAssertFalse(vm.isSignPlaybackProtected)
    XCTAssertFalse(vm.isPlaying)
    XCTAssertNil(vm.activeClip)
    XCTAssertEqual(vm.activeCaptionText, "hello")
    vm.submitPhrase("drink water")
    await vm.waitForLiveWorkerTurn()
    XCTAssertEqual(vm.activeCaptionText, "drink water")
  }

  func testCanonicalPlaybackAlsoUsesScopedCompletionAndRetainsClip() async throws {
    let vm = try stage()
    vm.selectOnDeviceEngine()
    vm.submitPhrase("hello")
    await vm.waitForLiveWorkerTurn()
    let clip = try XCTUnwrap(vm.activeClip)
    let first = try XCTUnwrap(vm.playbackGeneration)
    vm.playbackReady(generation: first)
    vm.playbackDisplayedEnd(generation: first)
    XCTAssertFalse(vm.isPlaying)
    vm.togglePlayback()
    XCTAssertEqual(vm.activeClip?.id, clip.id)
    XCTAssertNotEqual(first, vm.playbackGeneration)
    vm.recordProgress(1, generation: first)
    vm.finishPlayback(generation: first, reason: .displayedEnd)
    XCTAssertEqual(vm.playbackProgress, 0)
    XCTAssertTrue(vm.isPlaying)
  }

  func testClockHoldsPartialStreamAndFreezesAcrossSheetsThenRelaxes() {
    var clock = StagePlaybackClock()
    let token = UUID()
    clock.bind(token)
    for _ in 0..<30 {
      clock.advance(dt: 1, speed: 1, duration: 0.1, playing: true, final: false, frameInterval: 1 / 30)
    }
    XCTAssertFalse(clock.completed)
    XCTAssertEqual(clock.time, 2 / 30, accuracy: 1e-6)
    let held = clock.time
    clock.setOccluded(true)
    clock.advance(dt: 100, speed: 1, duration: 1, playing: true)
    clock.setOccluded(false)
    XCTAssertFalse(clock.bind(token))
    clock.advance(dt: 100, speed: 1, duration: 1, playing: true)
    XCTAssertEqual(held, clock.time)
    clock.advance(dt: 1 / 60, speed: 1, duration: 1, playing: true)
    XCTAssertGreaterThan(clock.time, held)
    for _ in 0..<60 { clock.advance(dt: 1 / 60, speed: 1, duration: 1, playing: true) }
    XCTAssertTrue(clock.completed)
    XCTAssertGreaterThan(clock.relaxation, 0)
    XCTAssertLessThan(clock.relaxation, 1)
    for _ in 0..<16 { clock.advance(dt: 1 / 60, speed: 1, duration: 1, playing: false) }
    XCTAssertEqual(clock.relaxation, 1)
    clock.bind(UUID())
    XCTAssertEqual(clock.relaxation, 0)
  }

  func testSixtyPlaybackAndMicrophoneTicksDoNotInvalidateSettings() async throws {
    let vm = try stage()
    vm.submitPhrase("你好")
    await vm.waitForLiveWorkerTurn()
    let token = try XCTUnwrap(vm.playbackGeneration)
    var invalidations = 0
    var samples = 0
    let changes = vm.objectWillChange.sink { invalidations += 1 }
    let updates = vm.playbackMonitor.$progress.dropFirst().sink { _ in samples += 1 }
    withExtendedLifetime((changes, updates)) {
      for i in 1...60 {
        vm.recordProgress(Double(i) / 61, generation: token)
        vm.playbackMonitor.audioLevel = CGFloat(i) / 60
      }
      XCTAssertEqual(samples, 60)
      XCTAssertEqual(invalidations, 0)
      vm.togglePlayback()
      XCTAssertGreaterThan(invalidations, 0)
    }
  }

  /// A real, tiny Core ML identity network (z[1,90,112] -> out). It exercises
  /// compilation and loading without shipping any trained model in the tests.
  private func makeBundle(payloadBytes: UInt64? = nil, lexicon: Bool = false) throws -> URL {
    let fm = FileManager.default
    let root = fm.temporaryDirectory.appendingPathComponent("\(UUID()).opendeaf", isDirectory: true)
    addTeardownBlock { try? FileManager.default.removeItem(at: root) }
    var paths = [String]()
    func write(_ path: String, _ data: Data) throws {
      let file = root.appendingPathComponent(path)
      try fm.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
      try data.write(to: file)
      paths.append(path)
    }
    let manifest = """
    {"schema":"opendeaf.edge.bundle.v1","model_name":"OpenDeaf1-0.8B","offline_100pct":true,
     "components":{"planner":{"dir":"planner","weights_file":"planner/weights","config_file":"config.json",
       "tokenizer_files":[],"strip_visual":true,"lora_merged":true},
       "motion_cfm":{"weights_file":"MotionCFMStep.mlpackage","dtype":"float16"},
       "motion_vae":{"weights_file":"MotionVAEDecode.mlpackage","dtype":"float32_coreml_geom"},
       "latent_stats":{"weights_file":"stats","dtype":"float32"},"lexicon":{}},
     "disk_budget":{"planner_int4_mb":0,"cfm_fp16_mb":0,"vae_fp16_mb":0,"lexicon_mb":0,"total_bundle_mb":0}}
    """
    try write("bundle_manifest.json", Data(manifest.utf8))
    try write("planner/weights", Data(UUID().uuidString.utf8))
    if let payloadBytes {
      let file = try FileHandle(forWritingTo: root.appendingPathComponent("planner/weights"))
      try file.truncate(atOffset: payloadBytes)
      try file.close()
    }
    if lexicon {
      let data = Data(repeating: 0, count: 112 * 2)
      try write("lexicon/hksl_lexicon_v3.bin", data)
      let index = """
      {"schema":"test","latent_dim":112,"dtype":"float16","total_frames":1,"num_clips":1,"num_entries":1,
       "bin_file":"hksl_lexicon_v3.bin","bin_sha256":"","entries":{"玩具":"toy"},
       "clips":{"toy":{"offset_frames":0,"num_frames":1,"source_dataset":"test"}},
       "aliases":{},"multi_expansions":{},"skip_particles":"","time_keys":[],"negation_keys":[],"wh_keys":[]}
      """
      try write("lexicon/hksl_lexicon_v3.json", Data(index.utf8))
    }
    let model = try XCTUnwrap(Data(base64Encoded:
      "CAMSJgoQCgF6GgsqCQoDAVpwEKCABFISCgNvdXQaCyoJCgMBWnAQoIAEoh8eChwKCGlkZW50aXR5EgF6GgNvdXSSCAcqBQ0AAIA/"))
    for name in ["MotionCFMStep", "MotionVAEDecode"] {
      let id = UUID()
      let package = """
      {"fileFormatVersion":"1.0.0","itemInfoEntries":{"\(id)":{"author":"com.apple.CoreML",
       "description":"Test identity","name":"model.mlmodel","path":"com.apple.CoreML/model.mlmodel"}},
       "rootModelIdentifier":"\(id)"}
      """
      try write("\(name).mlpackage/Manifest.json", Data(package.utf8))
      try write("\(name).mlpackage/Data/com.apple.CoreML/model.mlmodel", model)
    }
    let sha = try paths.map { try OfflineBundleManager.sha256Hex(of: root.appendingPathComponent($0)) + "  " + $0 }
    let index = root.appendingPathComponent("MANIFEST.sha256")
    try Data(sha.joined(separator: "\n").utf8).write(to: index)
    let digest = try OfflineBundleManager.sha256Hex(of: index)
    let cache = try XCTUnwrap(fm.urls(for: .cachesDirectory, in: .userDomainMask).first)
      .appendingPathComponent("OpenDeafCoreML/\(digest)")
    addTeardownBlock { try? FileManager.default.removeItem(at: cache) }
    return root
  }

  func test588MBPayloadWarmReceiptUnder20ms() async throws {
    // Sparse file exercises the complete cold hashing path without embedding real weights.
    let root = try makeBundle(payloadBytes: 588_000_000)
    let elapsed = try await Task.detached {
      let cold = try OfflineBundleManager.verifyBundle(at: root)
      XCTAssertFalse(cold.usedReceipt)
      let start = ProcessInfo.processInfo.systemUptime
      let warm = try OfflineBundleManager.verifyBundle(at: root)
      let ms = (ProcessInfo.processInfo.systemUptime - start) * 1000
      XCTAssertTrue(warm.usedReceipt)
      return ms
    }.value
    print("TIMING 588 MB sparse receipt \(elapsed) ms")
    XCTAssertLessThan(elapsed, 20)
  }

  func testReceiptHitUnder20msAndInvalidationByTimeSizeAndManifest() throws {
    let root = try makeBundle()
    let cold = try OfflineBundleManager.verifyBundle(at: root)
    XCTAssertFalse(cold.usedReceipt)
    let start = ProcessInfo.processInfo.systemUptime
    let warm = try OfflineBundleManager.verifyBundle(at: root)
    let ms = (ProcessInfo.processInfo.systemUptime - start) * 1000
    print("TIMING warm receipt \(ms) ms")
    XCTAssertTrue(warm.usedReceipt)
    XCTAssertLessThan(ms, 20)
    XCTAssertFalse(try OfflineBundleManager.verifyBundle(at: root, forceVerification: true).usedReceipt)
    let payload = root.appendingPathComponent("planner/weights")
    let stamp = Date(timeIntervalSince1970: 1_600_000_000)
    try FileManager.default.setAttributes([.modificationDate: stamp], ofItemAtPath: payload.path)
    XCTAssertFalse(try OfflineBundleManager.verifyBundle(at: root).usedReceipt)
    XCTAssertTrue(try OfflineBundleManager.verifyBundle(at: root).usedReceipt)
    let index = root.appendingPathComponent("MANIFEST.sha256")
    var manifest = try Data(contentsOf: index)
    manifest.append(10)
    try manifest.write(to: index)
    let changed = try OfflineBundleManager.verifyBundle(at: root)
    XCTAssertFalse(changed.usedReceipt)
    XCTAssertNotEqual(changed.manifestSHA256, cold.manifestSHA256)
    try Data([1]).write(to: payload)
    try FileManager.default.setAttributes([.modificationDate: stamp], ofItemAtPath: payload.path)
    XCTAssertThrowsError(try OfflineBundleManager.verifyBundle(at: root))
  }

  func testStartupAndModeSwitchCoalesceAndReuseRealCoreMLModels() async throws {
    let root = try makeBundle()
    let prefs = try defaults()
    let first = OfflineBundleManager(userDefaults: prefs, searchDirectories: [root])
    XCTAssertEqual(first.verificationState, .scanning)
    await first.waitForScan()
    XCTAssertTrue(first.coreMLState == .loading || first.coreMLState.isReady)
    async let a = first.ensureSynthesizerReady()
    async let b = first.ensureSynthesizerReady()
    let (left, right) = try await (a, b)
    XCTAssertTrue(left === right)
    XCTAssertTrue(first.coreMLState.isReady)
    let cfm = try XCTUnwrap(first.loadedCoreML?.cfmURL)
    let vae = try XCTUnwrap(first.loadedCoreML?.vaeURL)
    let digest = try XCTUnwrap(first.activeBundle?.manifestSHA256)
    for file in [cfm, vae] {
      XCTAssertEqual(file.pathExtension, "mlmodelc")
      XCTAssertEqual(file.deletingLastPathComponent().lastPathComponent, digest)
    }
    let reused = try await OfflineBundleManager.compiledModel(at: root.appendingPathComponent("MotionVAEDecode.mlpackage"),
                                                              component: .vae, digest: digest) { _ in
      XCTFail("Cache hit must not run the compiler")
      throw URLError(.cannotCreateFile)
    }
    XCTAssertEqual(reused, vae)
    let second = OfflineBundleManager(userDefaults: prefs, searchDirectories: [root], autoScan: false)
    let vm = AppViewModel(autoScheduleInitialPlan: false, offlineBundleManager: second, userDefaults: prefs)
    vm.selectOnDeviceEngine()
    XCTAssertTrue(second.isBusy)
    await second.waitForScan()
    XCTAssertTrue(second.coreMLState == .loading || second.coreMLState.isReady)
    _ = try await second.ensureSynthesizerReady()
    XCTAssertEqual(second.loadedCoreML?.cfmURL, cfm)
    XCTAssertEqual(second.loadedCoreML?.vaeURL, vae)
    print("TIMING warm fixture runtime \(second.loadDurationMs) ms")
    XCTAssertLessThan(second.loadDurationMs, 1000)
    XCTAssertFalse(second.isBusy)
  }

  func testSendDuringStartupUsesLexiconAndNeverCompletesAnUnmatchedRestPose() async throws {
    let root = try makeBundle(lexicon: true)
    let prefs = try defaults()
    prefs.set(true, forKey: OfflineBundleManager.offlineModeDefaultsKey)
    let manager = OfflineBundleManager(userDefaults: prefs, searchDirectories: [root])
    let vm = AppViewModel(autoScheduleInitialPlan: false, offlineBundleManager: manager, userDefaults: prefs)
    vm.submitPhrase("無此詞語")
    XCTAssertTrue(vm.isSignPlaybackProtected)
    await vm.waitForLiveWorkerTurn()
    let synth = try XCTUnwrap(manager.activeSynthesizer)
    let lexicon = await synth.lexiconBank
    let bank = try XCTUnwrap(lexicon)
    XCTAssertEqual(bank.compileClauses(text: "玩玩具", status6: .asserted).units.first?.matchedKey, "玩具")
    XCTAssertEqual(bank.loadClipLatents(clipID: "toy")?.values.count, 112)
    XCTAssertTrue(manager.coreMLState.isReady)
    XCTAssertFalse(vm.isPlaying)
    XCTAssertFalse(vm.hasPlayableMotion)
    XCTAssertNil(vm.activeMotionV3)
    XCTAssertEqual(vm.playbackProgress, 0)
    XCTAssertEqual(vm.selectedTier, .captionOnly)
    XCTAssertNotEqual(vm.playbackFinishReason, .displayedEnd)
  }

  func testDeadlineEscapesAnUnresponsiveLoader() async {
    let started = ProcessInfo.processInfo.systemUptime
    do {
      _ = try await OfflineBundleManager.withDeadline(timeout: .milliseconds(25)) {
        try await Task.sleep(for: .seconds(3))
        return 1
      }
      XCTFail("Expected timeout")
    } catch {
      XCTAssertEqual((error as? URLError)?.code, .timedOut)
      XCTAssertLessThan(ProcessInfo.processInfo.systemUptime - started, 1)
    }
  }
}
