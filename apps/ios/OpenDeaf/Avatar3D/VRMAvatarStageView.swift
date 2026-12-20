import Combine
import CryptoKit
import RealityKit
import SwiftUI
import UIKit
import VRMKit
import VRMRealityKit
import simd

enum SignerAvatar: String, CaseIterable, Identifiable {
  case sam, amy

  static let defaultsKey = "opendeaf_signer_avatar"
  var id: String { rawValue }
  var shortName: String { rawValue.capitalized }
  var displayName: String {
    switch self {
    case .sam: "Sam"
    case .amy: "Amy"
    }
  }
  var resourceName: String { "OpenDeaf_\(shortName)" }
  var next: Self {
    let cases = Self.allCases
    guard let index = cases.firstIndex(of: self) else { return .sam }
    return cases[(index + 1) % cases.count]
  }
  var modelURL: URL? {
    Bundle.main.url(forResource: resourceName, withExtension: "vrm")
      ?? Bundle.main.url(forResource: "OpenDeafHuman", withExtension: "vrm")
  }
}

/// The renderer owns the frame clock. Only the rounded readout needs SwiftUI updates.
@MainActor @Observable
public final class SignerOrbit {
  struct Readout: Equatable {
    var degrees = 0
    var pitch = 0
    var zoomPercent = 100
    var showsReset = false

    var detail: String {
      if abs(degrees) > 6 { return String(format: "%+d°", degrees) }
      if zoomPercent != 100 { return String(format: "%.2f×", Double(zoomPercent) / 100) }
      return String(format: "%+d°", pitch == 0 ? degrees : pitch)
    }
  }

  private(set) var readout = Readout()
  // Yaw and pitch in degrees, then magnification.
  @ObservationIgnored private(set) var pose: SIMD3<Float>
  @ObservationIgnored private var target: SIMD3<Float>
  @ObservationIgnored private var velocity = SIMD3<Float>.zero

  init(yaw: Float = 0) {
    pose = Self.limited([yaw, 0, 1])
    target = pose
    updateReadout()
  }

  private static func limited(_ value: SIMD3<Float>) -> SIMD3<Float> {
    simd_clamp(value, [-85, -16, 0.82], [85, 20, 1.45])
  }

  func present(yaw: Float = 0) {
    target = Self.limited([yaw, 0, 1])
    velocity = .zero
  }

  func togglePreset() {
    present(yaw: abs(target.x) < 1 ? 45 : 0)
  }

  func drag(yaw: Float = 0, pitch: Float = 0, scale: Float = 1) {
    pose = Self.limited([pose.x + yaw, pose.y + pitch, pose.z * scale])
    target = pose
    velocity = .zero
    updateReadout()
  }

  func release(yaw: Float = 0, pitch: Float = 0, zoom: Float = 0) {
    // Limit the distance a fast flick can carry the camera beyond the finger.
    let travel = simd_clamp(SIMD3(yaw, pitch, zoom) / 18, [-18, -5, -0.09], [18, 5, 0.09])
    target = Self.limited(pose + travel)
    velocity = (target - pose) * 18
  }

  func advance(dt: TimeInterval) {
    guard dt > 0, pose != target || velocity != .zero else { return }
    // Closed-form critically damped spring, independent of display refresh rate.
    let t = Float(dt)
    let decay = exp(-18 * t)
    let offset = pose - target
    let tangent = velocity + 18 * offset
    pose = Self.limited(target + (offset + t * tangent) * decay)
    velocity = (velocity - 18 * t * tangent) * decay
    if simd_length_squared(pose - target) < 1e-7 {
      pose = target
      velocity = .zero
    }
    updateReadout()
  }

  private func updateReadout() {
    let value = Readout(
      degrees: Int(pose.x.rounded()), pitch: Int(pose.y.rounded()), zoomPercent: Int((pose.z * 100).rounded()),
      showsReset: abs(pose.x) > 6 || abs(pose.y) > 5 || abs(pose.z - 1) >= 0.005)
    if readout != value { readout = value }
  }
}

struct RigCapabilityManifest: Decodable {
  static let wireBones: [HumanoidBone] = [
    .hips, .spine, .chest, .upperChest, .neck, .head,
    .leftShoulder, .leftUpperArm, .leftLowerArm, .leftHand,
    .rightShoulder, .rightUpperArm, .rightLowerArm, .rightHand,
    .leftUpperLeg, .leftLowerLeg, .leftFoot, .leftToes,
    .rightUpperLeg, .rightLowerLeg, .rightFoot, .rightToes,
    .leftEye, .rightEye, .jaw,
    .leftThumbMetacarpal, .leftThumbProximal, .leftThumbDistal,
    .leftIndexProximal, .leftIndexIntermediate, .leftIndexDistal,
    .leftMiddleProximal, .leftMiddleIntermediate, .leftMiddleDistal,
    .leftRingProximal, .leftRingIntermediate, .leftRingDistal,
    .leftLittleProximal, .leftLittleIntermediate, .leftLittleDistal,
    .rightThumbMetacarpal, .rightThumbProximal, .rightThumbDistal,
    .rightIndexProximal, .rightIndexIntermediate, .rightIndexDistal,
    .rightMiddleProximal, .rightMiddleIntermediate, .rightMiddleDistal,
    .rightRingProximal, .rightRingIntermediate, .rightRingDistal,
    .rightLittleProximal, .rightLittleIntermediate, .rightLittleDistal,
  ]

  enum JawDriverMode: String, Decodable {
    case legacyWeldedTeeth = "legacy_54_welded_teeth"
    case morphTeethSynced = "morph_54_teeth_synced"
    case articulated = "articulated_55"
  }

  let assetSHA256: String
  let jawDriverMode: JawDriverMode
  let destinationJawGainRad: Float
  let calibrationVersion: String
  let tongueOut: Bool
  let eyeLookMorphsAreResidual: Bool?
  let pinchCalibrations: [MotionWireV3.PinchCalibration]?

  private static func articulated(_ digest: String) -> Self {
    Self(assetSHA256: digest, jawDriverMode: .articulated, destinationJawGainRad: 0.25,
         calibrationVersion: "openDeaf-rig-v2.0", tongueOut: true,
         eyeLookMorphsAreResidual: true, pinchCalibrations: nil)
  }

  static let rigV2 = articulated("4fea45ab475cf2406e0f89452c6cfe1a6a72c0c656d00a409bff3fcba758ef73")

  static let bundled = Self(
    assetSHA256: "c78e995bff78e573c4b7677d893afa8d2b69138257541e72dd8f431e2d541448",
    jawDriverMode: .legacyWeldedTeeth, destinationJawGainRad: 0.25,
    calibrationVersion: "legacy_valid_v1", tongueOut: false,
    eyeLookMorphsAreResidual: false, pinchCalibrations: nil)

  // Keep the two optional signer digests available when the optional JSON registry
  // isn't copied into the application. Future rigs can use the registry directly.
  static let builtIn = [
    rigV2, bundled,
    articulated("9659036accf57226d87f4d6e16e93387d84fe3962944841b04ec817b96df6fa5"),
    articulated("92a766d599c2dd667de465496da5655452c271878b0f32ac3dbf4d991402a07d"),
  ]

  static func verified(digest: String, boundCount: Int, hasJaw: Bool,
                       manifests: [Self] = builtIn) -> Self? {
    guard let manifest = manifests.first(where: { $0.assetSHA256 == digest }),
          manifest.destinationJawGainRad.isFinite, manifest.destinationJawGainRad > 0
    else { return nil }
    switch manifest.jawDriverMode {
    case .articulated:
      return boundCount == 55 && hasJaw ? manifest : nil
    case .morphTeethSynced, .legacyWeldedTeeth:
      return boundCount == 54 && !hasJaw ? manifest : nil
    }
  }

  var supportsTongueOut: Bool { jawDriverMode != .legacyWeldedTeeth && tongueOut }
}

/// Calibrated studio 3-point + catchlight lighting preset tuned for Deaf sign readability
/// (high-contrast hand/finger silhouette separation against both Dark Obsidian and Daylight backdrops).
public struct StudioLightingProfile: Equatable, Sendable {
  public let keyDirection: SIMD3<Float>
  public let keyColor: SIMD3<Float>
  public let keyIntensity: Float
  public let fillPosition: SIMD3<Float>
  public let fillColor: SIMD3<Float>
  public let fillIntensity: Float
  public let rimPosition: SIMD3<Float>
  public let rimColor: SIMD3<Float>
  public let rimIntensity: Float
  public let counterRimPosition: SIMD3<Float>
  public let counterRimColor: SIMD3<Float>
  public let counterRimIntensity: Float
  public let catchlightPosition: SIMD3<Float>
  public let catchlightColor: SIMD3<Float>
  public let catchlightIntensity: Float
  public let mtoonAmbient: SIMD3<Float>

  public static let obsidianDark = StudioLightingProfile(
    keyDirection: SIMD3(-1.65, 2.35, 3.15),
    keyColor: SIMD3(1.0, 0.945, 0.875),
    keyIntensity: 1450,
    fillPosition: SIMD3(2.35, 1.05, 2.65),
    fillColor: SIMD3(0.84, 0.92, 1.0),
    fillIntensity: 700,
    rimPosition: SIMD3(0.95, 2.15, -2.75),
    rimColor: SIMD3(0.62, 0.95, 0.90),
    rimIntensity: 1180,
    counterRimPosition: SIMD3(-1.35, 1.55, -2.65),
    counterRimColor: SIMD3(0.76, 0.88, 1.0),
    counterRimIntensity: 540,
    catchlightPosition: SIMD3(0.0, 0.30, 3.40),
    catchlightColor: SIMD3(1.0, 0.975, 0.95),
    catchlightIntensity: 290,
    mtoonAmbient: SIMD3(0.30, 0.34, 0.38)
  )

  public static let daylightLight = StudioLightingProfile(
    keyDirection: SIMD3(-1.65, 2.35, 3.15),
    keyColor: SIMD3(1.0, 0.96, 0.91),
    keyIntensity: 1620,
    fillPosition: SIMD3(2.35, 1.05, 2.65),
    fillColor: SIMD3(0.88, 0.94, 1.0),
    fillIntensity: 860,
    rimPosition: SIMD3(0.95, 2.15, -2.75),
    rimColor: SIMD3(0.82, 0.94, 0.98),
    rimIntensity: 840,
    counterRimPosition: SIMD3(-1.35, 1.55, -2.65),
    counterRimColor: SIMD3(0.86, 0.92, 1.0),
    counterRimIntensity: 420,
    catchlightPosition: SIMD3(0.0, 0.30, 3.40),
    catchlightColor: SIMD3(1.0, 0.985, 0.97),
    catchlightIntensity: 340,
    mtoonAmbient: SIMD3(0.44, 0.47, 0.50)
  )

  public static func profile(isLightSurface: Bool) -> StudioLightingProfile {
    isLightSurface ? .daylightLight : .obsidianDark
  }
}

/// Natural organic idle eye-blink and chest breathing micro-motion helpers.
/// Strictly gated so active signing ARKit blendshapes and 55-bone poses are NEVER overridden.
public enum StudioMicroMotion {
  /// Deterministic varied inter-blink cadence (seconds) mimicking relaxed human blink rhythm.
  private static let blinkIntervals: [Double] = [3.4, 4.7, 2.9, 5.1, 3.8]
  private static let totalCycleDuration: Double = blinkIntervals.reduce(0, +)

  /// Asymmetric natural human blink curve in `[0, 1]`: quick lid close (~55 ms), smooth open (~120 ms).
  public static func naturalBlinkWeight(at elapsed: TimeInterval) -> Float {
    guard elapsed.isFinite, elapsed >= 0 else { return 0 }
    var cursor = elapsed.truncatingRemainder(dividingBy: totalCycleDuration)
    for interval in blinkIntervals {
      if cursor < interval {
        let closeDuration = 0.055
        let openDuration = 0.120
        let blinkStart = interval - (closeDuration + openDuration)
        guard cursor >= blinkStart else { return 0 }
        let local = cursor - blinkStart
        if local < closeDuration {
          let u = local / closeDuration
          return Float(sin(u * Double.pi * 0.5))
        } else {
          let u = min(1.0, (local - closeDuration) / openDuration)
          let eased = 0.5 * (1.0 + cos(u * Double.pi))
          return Float(eased)
        }
      }
      cursor -= interval
    }
    return 0
  }

  /// Gentle idle respiratory chest pitch (radians), strictly scaled by `idleBlend ∈ [0, 1]`.
  public static func idleBreathingPitchRad(at elapsed: TimeInterval, idleBlend: Float) -> Float {
    guard elapsed.isFinite, idleBlend > 1e-4 else { return 0 }
    let primary = sin(Float(elapsed) * 1.44)
    let secondary = sin(Float(elapsed) * 2.88 + 0.6) * 0.18
    return (primary + secondary) * 0.010 * min(1, max(0, idleBlend))
  }

  /// Resolves final blink channel value: NEVER overrides observed ARKit blink during active signing.
  public static func resolvedBlinkWeight(
    observedValue: Float,
    faceMask: UInt64,
    isActivelySigning: Bool,
    elapsed: TimeInterval
  ) -> Float {
    let clampedObserved = min(1, max(0, observedValue))
    if MotionWireV3.allowsSyntheticBlink(faceMask: faceMask) {
      return naturalBlinkWeight(at: elapsed)
    }
    if !isActivelySigning {
      return max(clampedObserved, naturalBlinkWeight(at: elapsed))
    }
    return clampedObserved
  }
}

/// RealityKit is the only writer of clip time. A UI progress sample is never a seek command.
struct StagePlaybackClock {
  private(set) var token: UUID?
  private(set) var time: TimeInterval = 0
  private(set) var isOccluded = false
  private(set) var completed = false
  private(set) var restTime: TimeInterval = 0
  private var firstTick = true

  @discardableResult
  mutating func bind(_ token: UUID?) -> Bool {
    guard self.token != token else { return false }
    self.token = token
    time = 0
    restTime = 0
    completed = false
    firstTick = true
    return true
  }

  mutating func setOccluded(_ hidden: Bool) {
    if hidden != isOccluded { firstTick = true }
    isOccluded = hidden
  }

  /// Discard suspended time, display frame zero, and hold incomplete streams at their last valid frame.
  mutating func advance(dt: TimeInterval, speed: Double, duration: Double, playing: Bool,
                        final: Bool = true, frameInterval: Double = 0, loop: Bool = false) {
    guard !isOccluded, duration > 0 else { return }
    let delta = dt.isFinite ? min(1.0 / 20, max(0, dt)) : 0
    if completed { restTime += delta; return }
    guard playing else { firstTick = true; return }
    if firstTick { firstTick = false; return }
    let next = time + delta * speed
    if !final {
      time = min(next, max(0, duration - frameInterval))
    } else if loop {
      time = next.truncatingRemainder(dividingBy: duration)
    } else {
      time = min(next, duration)
      completed = time >= duration
    }
  }

  var relaxation: Double {
    let u = min(1, restTime / 0.24)
    return u * u * (3 - 2 * u)
  }
}

/// A host can provide a local signer with its own trusted calibration.
struct StageRig {
  let url: URL
  let manifest: RigCapabilityManifest
}

private struct StageRigKey: EnvironmentKey {
  static let defaultValue: StageRig? = nil
}

extension EnvironmentValues {
  var stageRig: StageRig? {
    get { self[StageRigKey.self] }
    set { self[StageRigKey.self] = newValue }
  }
}

/// RealityKit stage for canonical pose clips and revision-tagged v3 playback.
@available(iOS 18.0, *)
public struct VRMAvatarStageView: View {
  let clip: CanonicalClip?
  let motion: MotionPlayback?
  let playbackToken: UUID?
  let isStageOccluded: Bool
  let onReady: @MainActor (UUID) -> Void
  let onFinish: @MainActor (UUID, PlaybackFinishReason) -> Void
  let speed: PlaybackSpeed
  let isLightSurface: Bool
  let customVrmURL: URL?
  let cameraYawDegrees: Float
  let loopMotionV3: Bool
  let exportBridge: SignStageExportBridge?
  @Binding var isPlaying: Bool
  @Binding var progress: Double

  @AppStorage(SignerAvatar.defaultsKey) private var selectedAvatar: SignerAvatar = .sam
  @Environment(\.odLang) private var language
  @Environment(\.stageRig) private var stageRig
  @StateObject private var controller: VRMStageController
  @Environment(\.odTheme) private var theme

  public init(
    clip: CanonicalClip?,
    motion: MotionPlayback? = nil,
    playbackToken: UUID? = nil,
    isStageOccluded: Bool = false,
    isPlaying: Binding<Bool>,
    speed: PlaybackSpeed,
    progress: Binding<Double>,
    isLightSurface: Bool = false,
    customVrmURL: URL? = nil,
    cameraYawDegrees: Float = 0,
    orbit: SignerOrbit? = nil,
    loopMotionV3: Bool = true,
    exportBridge: SignStageExportBridge? = nil,
    onReady: @escaping @MainActor (UUID) -> Void = { _ in },
    onFinish: @escaping @MainActor (UUID, PlaybackFinishReason) -> Void = { _, _ in }
  ) {
    _controller = StateObject(wrappedValue: VRMStageController(orbit: orbit, yaw: cameraYawDegrees))
    self.clip = clip
    self.motion = motion
    self.playbackToken = motion?.generation ?? playbackToken
    self.isStageOccluded = isStageOccluded
    self.onReady = onReady
    self.onFinish = onFinish
    self._isPlaying = isPlaying
    self.speed = speed
    self._progress = progress
    self.isLightSurface = isLightSurface
    self.customVrmURL = customVrmURL
    self.cameraYawDegrees = cameraYawDegrees
    self.loopMotionV3 = loopMotionV3
    self.exportBridge = exportBridge
  }

  public var body: some View {
    ZStack {
      if controller.loadFailed {
        VStack(spacing: 10) {
          Image(systemName: "person.crop.circle.badge.exclamationmark")
            .font(.system(size: 36))
            .foregroundStyle(theme.textSecondary)
          Text(L10n(language).t("未能載入手語員", "无法加载手语员", "Couldn’t load signer"))
            .font(OpenDeafType.monoSmall)
            .foregroundStyle(theme.textSecondary)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
      } else {
        #if os(iOS)
        VRMRealityCanvasView(controller: controller, isStageOccluded: isStageOccluded) {
          syncControllerInput()
        }
        #else
        RealityView { content in
          controller.installScene(into: &content)
        } update: { _ in
          syncControllerInput()
        }
        .onDisappear { controller.uninstallScene() }
        #endif
      }

      if controller.isLoading {
        VStack(spacing: 10) {
          ProgressView()
            .tint(theme.neural)
          Text(L10n(language).t("載入手語員中…", "正在加载手语员…", "Loading signer…"))
            .font(OpenDeafType.monoSmall)
            .foregroundStyle(theme.textSecondary)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
        .background(.ultraThinMaterial, in: Capsule())
      }
    }
    .task(id: stageRig?.manifest.assetSHA256 ?? customVrmURL?.absoluteString ?? selectedAvatar.rawValue) {
      syncControllerInput()
      await controller.loadAvatar(customURL: customVrmURL, avatar: selectedAvatar, stageRig: stageRig)
    }
    .onChange(of: clip?.id) { _, _ in syncControllerInput() }
    .onChange(of: motion) { _, _ in syncControllerInput() }
    .onChange(of: speed) { _, _ in syncControllerInput() }
    .onChange(of: cameraYawDegrees) { _, yaw in controller.orbit.present(yaw: yaw) }
    .onChange(of: isLightSurface) { _, _ in syncControllerInput() }
    .onChange(of: isPlaying) { _, _ in syncControllerInput() }
    .onChange(of: playbackToken) { _, _ in syncControllerInput() }
    .task(id: controller.loadFailed ? playbackToken : nil) {
      if controller.loadFailed, let playbackToken {
        onFinish(playbackToken, .vrmFailure)
      }
    }
  }

  static func averageSmile(left: Float?, right: Float?) -> Float {
    ((left ?? 0) + (right ?? 0)) * 0.5
  }

  private func syncControllerInput() {
    if let exportBridge {
      exportBridge.handler = controller
    }
    controller.syncInput(
      clip: clip, motion: motion, playbackToken: playbackToken, speed: speed,
      isLightSurface: isLightSurface,
      loopMotionV3: loopMotionV3,
      isPlaying: $isPlaying, progress: $progress, onReady: onReady, onFinish: onFinish)
  }
}

#if os(iOS)
@available(iOS 18.0, *)
private struct VRMRealityCanvasView: UIViewRepresentable {
  let controller: VRMStageController
  let isStageOccluded: Bool
  let onUpdate: () -> Void

  @MainActor
  final class Coordinator: NSObject {
    weak var controller: VRMStageController?
    var canvas: ARView?
    var still: UIView?

    // A non-AR view has no AR session to pause. Keep the loaded rig but take
    // its Metal surface out of the window and unsubscribe from scene updates.
    func setOccluded(_ hidden: Bool, in host: UIView) {
      guard let canvas, hidden == (canvas.superview != nil) else { return }
      if hidden {
        controller?.suspendScene()
        if let snapshot = canvas.snapshotView(afterScreenUpdates: false) {
          snapshot.frame = host.bounds
          snapshot.autoresizingMask = [.flexibleWidth, .flexibleHeight]
          host.addSubview(snapshot)
          still = snapshot
        }
        canvas.removeFromSuperview()
      } else {
        canvas.frame = host.bounds
        host.addSubview(canvas)
        controller?.installScene(into: canvas)
        still?.removeFromSuperview()
        still = nil
      }
    }

    private var previousTranslation = CGPoint.zero
    private var previousScale: CGFloat = 1

    func installGestures(on view: ARView) {
      let pan = UIPanGestureRecognizer(target: self, action: #selector(panStage))
      pan.maximumNumberOfTouches = 1
      let pinch = UIPinchGestureRecognizer(target: self, action: #selector(zoomStage))
      let reset = UITapGestureRecognizer(target: self, action: #selector(resetStage))
      reset.numberOfTapsRequired = 2
      view.addGestureRecognizer(pan)
      view.addGestureRecognizer(pinch)
      view.addGestureRecognizer(reset)
    }

    @objc private func panStage(_ gesture: UIPanGestureRecognizer) {
      guard let orbit = controller?.orbit, let view = gesture.view else { return }
      let horizontal = -150 / max(1, view.bounds.width)
      let vertical = 55 / max(1, view.bounds.height)
      switch gesture.state {
      case .began, .changed:
        // Keep UIKit's velocity history intact for the release.
        if gesture.state == .began { previousTranslation = .zero }
        let current = gesture.translation(in: view)
        orbit.drag(yaw: Float((current.x - previousTranslation.x) * horizontal),
                   pitch: Float((current.y - previousTranslation.y) * vertical))
        previousTranslation = current
      case .ended:
        let speed = gesture.velocity(in: view)
        orbit.release(yaw: Float(speed.x * horizontal), pitch: Float(speed.y * vertical))
      default: break
      }
    }

    @objc private func zoomStage(_ gesture: UIPinchGestureRecognizer) {
      guard let orbit = controller?.orbit else { return }
      switch gesture.state {
      case .began, .changed:
        if gesture.state == .began { previousScale = 1 }
        let current = max(0.001, gesture.scale)
        orbit.drag(scale: Float(current / previousScale))
        previousScale = current
      case .ended:
        orbit.release(zoom: Float(gesture.velocity / previousScale) * orbit.pose.z)
      default: break
      }
    }

    @objc private func resetStage() {
      controller?.orbit.present()
    }
  }

  func makeCoordinator() -> Coordinator {
    let coordinator = Coordinator()
    coordinator.controller = controller
    return coordinator
  }

  func makeUIView(context: Context) -> UIView {
    let host = UIView()
    let view = ARView(frame: .zero, cameraMode: .nonAR, automaticallyConfigureSession: false)
    view.isOpaque = false
    view.backgroundColor = .clear
    view.environment.background = .color(.clear)
    view.renderOptions = [.disableMotionBlur, .disableDepthOfField, .disableCameraGrain]
    context.coordinator.controller = controller
    if controller.isInteractive { context.coordinator.installGestures(on: view) }
    view.autoresizingMask = [.flexibleWidth, .flexibleHeight]
    context.coordinator.canvas = view
    context.coordinator.setOccluded(isStageOccluded, in: host)
    onUpdate()
    return host
  }

  func updateUIView(_ uiView: UIView, context: Context) {
    context.coordinator.controller = controller
    context.coordinator.setOccluded(isStageOccluded, in: uiView)
    onUpdate()
  }

  static func dismantleUIView(_ uiView: UIView, coordinator: Coordinator) {
    if let canvas = coordinator.canvas { coordinator.controller?.uninstallScene(from: canvas) }
    coordinator.canvas = nil
  }
}
#endif

@available(iOS 18.0, *)
@MainActor
private final class VRMStageController: ObservableObject, SignStageExportHandler {
  @Published var isLoading = true
  @Published var loadFailed = false

  private let worldAnchor = AnchorEntity(world: .zero)
  private let stageAnchor = Entity()
  private let avatarRoot = Entity()
  private weak var arView: ARView?
  private var isExportCapturing = false
  private var nextRenderContinuation: CheckedContinuation<Void, Never>?
  private var cameraEntity: PerspectiveCamera?
  private var keyLightEntity: DirectionalLight?
  private var fillLightEntity: DirectionalLight?
  private var rimLightEntity: DirectionalLight?
  private var counterRimLightEntity: DirectionalLight?
  private var catchlightEntity: DirectionalLight?
  private var isLightSurface = false
  private var appliedLightSurface: Bool?
  private var vrmEntity: VRMEntity?
  private var updateSub: Cancellable?
  private var contentUpdateSub: EventSubscription?
  private var rig: CapturedRig?
  private var v3Rig: CapturedV3Rig?

  private var clip: CanonicalClip?
  private var motion: MotionPlayback?
  private var readyGeneration: UUID?
  private var finishedGeneration: UUID?
  private var onReady: @MainActor (UUID) -> Void = { _ in }
  private var onFinish: @MainActor (UUID, PlaybackFinishReason) -> Void = { _, _ in }
  private var requestedLoadID: UUID?
  private var installedBundleURL: URL?
  private var installedManifest: RigCapabilityManifest?
  private var ownedExpressions = Set<ExpressionKey>()
  private var stageOwnsEyeOrientation = false
  private var forearms = [MotionWireV3.ForearmTwistTracker(), MotionWireV3.ForearmTwistTracker()]
  private var forearmIndex: Int?
  private var previousTwist = SIMD2<Float>.zero
  private var currentTwist = SIMD2<Float>.zero
  private var poseWindow: (firstIndex: Int, first: MotionWireV3.Frame, lastIndex: Int, last: MotionWireV3.Frame)?
  private var rootSupport: [Bool] = [false, false, false]
  private var speed: PlaybackSpeed = .normal
  let orbit: SignerOrbit
  let isInteractive: Bool
  private var appliedPose: SIMD3<Float>?
  private let lightRig = Entity()
  private var loopMotionV3 = true
  private var isPlayingBinding: Binding<Bool>?
  private var progressBinding: Binding<Double>?

  private var elapsed: TimeInterval = 0
  private var idleBreathBlend: Float = 0
  private var activeDriver: DriverMode = .v1
  private var clock = StagePlaybackClock()
  private var v3RootRef: SIMD3<Float>?
  private var transitionFromRotations = [Int: simd_quatf]()
  private var transitionElapsed: TimeInterval = 0
  private let transitionDuration: TimeInterval = 0.18
  private var lastRenderedProgress: Double = -1
  private var lastRenderedClipID: String?
  private let cameraRadius: Float = 4.28
  private let cameraTarget = SIMD3<Float>(0, -0.03, 0)
  private var activeCameraPosition = SIMD3<Float>(0, -0.03, 4.28)

  private enum DriverMode { case v1, v3 }


  private struct BoneRest {
    let entity: Entity
    let restStageRot: simd_quatf
    let restStageDir: SIMD3<Float>
  }

  private struct PalmRest {
    let hand: Entity
    let restHandRot: simd_quatf
    let restPalmBasisInv: simd_quatf
    let fingerReset: [(Entity, simd_quatf)]
    let fingers: [[BoneRest?]]
  }

  private struct CapturedRig {
    let availableExpressions: Set<ExpressionKey>
    let hips: BoneRest?
    let spine: BoneRest?
    let chest: BoneRest?
    let neck: BoneRest?
    let head: BoneRest?
    let shoulders: [BoneRest?]
    let upperArms: [BoneRest?]
    let lowerArms: [BoneRest?]
    let palms: [PalmRest?]
    let armLengths: MotionRefiner.ArmLengths?
    let allPosedEntities: [Entity]
  }

  private struct BoundV3Bone {
    let wireIndex: Int
    let entity: Entity
    let restLocal: simd_quatf
    let preQuat: simd_quatf   // P_j = L_j * W_j^-1 * C_a^-1
    let postQuat: simd_quatf  // S_j = C_j * W_j
    let missingAncestors: [Int]
  }

  private struct CapturedV3Rig {
    let bound: [BoundV3Bone]
    let boundByWire: [Int: BoundV3Bone]
    let allEntities: [Entity]
    let hipsNode: Entity?
    let hipsRestPos: SIMD3<Float>
    let hipsParentStageInv: simd_quatf
    let hipsRootScale: Float
  }

  init(orbit: SignerOrbit?, yaw: Float) {
    self.orbit = orbit ?? SignerOrbit(yaw: yaw)
    isInteractive = orbit != nil
    stageAnchor.addChild(avatarRoot)
    worldAnchor.addChild(stageAnchor)
  }

  private func ensureCameraAndLights() {
    if cameraEntity == nil || cameraEntity?.parent !== stageAnchor {
      for child in Array(stageAnchor.children) where child !== avatarRoot { child.removeFromParent() }
      let camera = PerspectiveCamera()
      camera.camera.fieldOfViewInDegrees = 35.5
      cameraEntity = camera
      stageAnchor.addChild(camera)
      stageAnchor.addChild(lightRig)
      updateCameraTransform(force: true)

      // Studio 3-point + counter-rim + subtle eye catchlight rig calibrated for Deaf sign legibility.
      let key = DirectionalLight()
      key.shadow = DirectionalLightComponent.Shadow(maximumDistance: 6.0, depthBias: 0.008)
      let fill = DirectionalLight()
      let rim = DirectionalLight()
      let counterRim = DirectionalLight()
      let catchlight = DirectionalLight()

      keyLightEntity = key
      fillLightEntity = fill
      rimLightEntity = rim
      counterRimLightEntity = counterRim
      catchlightEntity = catchlight
      appliedLightSurface = nil

      for light in [key, fill, rim, counterRim, catchlight] {
        lightRig.addChild(light)
      }
      applyStudioLighting(isLight: isLightSurface, force: true)
    }
    if avatarRoot.parent !== stageAnchor {
      stageAnchor.addChild(avatarRoot)
    }
    if stageAnchor.parent !== worldAnchor {
      worldAnchor.addChild(stageAnchor)
    }
  }

  private func uiColor(_ rgb: SIMD3<Float>) -> UIColor {
    UIColor(red: CGFloat(rgb.x), green: CGFloat(rgb.y), blue: CGFloat(rgb.z), alpha: 1)
  }

  private func applyStudioLighting(isLight: Bool, force: Bool = false) {
    guard force || appliedLightSurface != isLight else { return }
    appliedLightSurface = isLight
    let profile = StudioLightingProfile.profile(isLightSurface: isLight)

    if let key = keyLightEntity {
      key.light.color = uiColor(profile.keyColor)
      key.light.intensity = profile.keyIntensity
      key.look(at: cameraTarget, from: profile.keyDirection, relativeTo: lightRig)
    }
    if let fill = fillLightEntity {
      fill.light.color = uiColor(profile.fillColor)
      fill.light.intensity = profile.fillIntensity
      fill.look(at: cameraTarget, from: profile.fillPosition, relativeTo: lightRig)
    }
    if let rim = rimLightEntity {
      rim.light.color = uiColor(profile.rimColor)
      rim.light.intensity = profile.rimIntensity
      rim.look(at: cameraTarget, from: profile.rimPosition, relativeTo: lightRig)
    }
    if let counterRim = counterRimLightEntity {
      counterRim.light.color = uiColor(profile.counterRimColor)
      counterRim.light.intensity = profile.counterRimIntensity
      counterRim.look(at: cameraTarget, from: profile.counterRimPosition, relativeTo: lightRig)
    }
    if let catchlight = catchlightEntity {
      catchlight.light.color = uiColor(profile.catchlightColor)
      catchlight.light.intensity = profile.catchlightIntensity
      catchlight.look(at: cameraTarget, from: profile.catchlightPosition, relativeTo: lightRig)
    }

    if let entity = vrmEntity {
      entity.setMToonLighting(
        direction: lightRig.orientation.act(profile.keyDirection),
        color: profile.keyColor,
        ambient: profile.mtoonAmbient
      )
    }
  }

  /// Non-destructively refines PBR skin and clothing roughness/metallic response for studio clarity
  /// without ever modifying MToon `CustomMaterial` shaders, textures, or bone bindings.
  private func calibrateStudioMaterials(on root: Entity) {
    func walk(_ entity: Entity) {
      if var model = entity.components[ModelComponent.self] {
        var didChange = false
        let entityName = entity.name.lowercased()
        let updatedMaterials: [RealityKit.Material] = model.materials.map { rawMat in
          guard var pbr = rawMat as? PhysicallyBasedMaterial else {
            return rawMat
          }
          let matName = (pbr.name ?? "").lowercased()
          let token = "\(entityName) \(matName)"
          let isClothingOrHair =
            token.contains("shirt") || token.contains("polo") || token.contains("cloth")
            || token.contains("top") || token.contains("jacket") || token.contains("coat")
            || token.contains("pants") || token.contains("trouser") || token.contains("hair")
          let isSkin =
            token.contains("skin") || token.contains("face") || token.contains("body")
            || token.contains("hand") || token.contains("head") || token.contains("neck")

          if isClothingOrHair {
            pbr.metallic = .init(floatLiteral: 0.0)
            if pbr.roughness.texture == nil {
              pbr.roughness = .init(floatLiteral: max(0.82, pbr.roughness.scale))
            }
            didChange = true
          } else if isSkin {
            pbr.metallic = .init(floatLiteral: 0.0)
            if pbr.roughness.texture == nil {
              let clamped = min(0.74, max(0.56, pbr.roughness.scale))
              pbr.roughness = .init(floatLiteral: clamped)
            }
            didChange = true
          }
          return pbr
        }
        if didChange {
          model.materials = updatedMaterials
          entity.components.set(model)
        }
      }
      for child in entity.children {
        walk(child)
      }
    }
    walk(root)
  }

  #if os(iOS)
  func suspendScene() {
    clock.setOccluded(true)
    updateSub?.cancel()
    updateSub = nil
  }

  func installScene(into arView: ARView) {
    clock.setOccluded(false)
    self.arView = arView
    ensureCameraAndLights()
    if worldAnchor.scene !== arView.scene {
      worldAnchor.removeFromParent()
      arView.scene.addAnchor(worldAnchor)
    }
    updateSub?.cancel()
    updateSub = arView.scene.subscribe(to: SceneEvents.Update.self) { [weak self] event in
      MainActor.assumeIsolated {
        self?.stepFrame(dt: event.deltaTime)
      }
    }
  }

  func uninstallScene(from view: ARView) {
    guard self.arView === view || self.arView == nil else { return }
    self.arView = nil
    uninstallScene()
  }
  #endif

  func installScene(into content: inout RealityViewCameraContent) {
    #if os(iOS)
      content.camera = .virtual
    #endif
    guard stageAnchor.scene == nil else { return }
    ensureCameraAndLights()
    content.add(worldAnchor)

    contentUpdateSub?.cancel()
    contentUpdateSub = content.subscribe(to: SceneEvents.Update.self) { [weak self] event in
      MainActor.assumeIsolated {
        self?.stepFrame(dt: event.deltaTime)
      }
    }
  }

  func uninstallScene() {
    if let cont = nextRenderContinuation {
      nextRenderContinuation = nil
      cont.resume()
    }
    updateSub?.cancel()
    updateSub = nil
    contentUpdateSub?.cancel()
    contentUpdateSub = nil
    worldAnchor.removeFromParent()
    // Keep the installed rig in the controller so a transient view removal can reuse it.
    for light in Array(lightRig.children) { light.removeFromParent() }
    cameraEntity = nil
    keyLightEntity = nil
    fillLightEntity = nil
    rimLightEntity = nil
    counterRimLightEntity = nil
    catchlightEntity = nil
    appliedLightSurface = nil
    for child in Array(stageAnchor.children) where child !== avatarRoot { child.removeFromParent() }
  }

  // MARK: - SignStageExportHandler (GIF & WhatsApp MP4 Capture)

  var canExportCurrentSign: Bool {
    guard !isLoading, requestedLoadID == nil, vrmEntity != nil, arView != nil else { return false }
    return currentSignDurationSeconds > 0
  }

  var currentSignDurationSeconds: Double {
    if let motion, motion.frameCount > 0 {
      return Double(motion.frameCount) / Double(motion.ledger.start.fps)
    }
    if let clip, clip.durationSeconds > 0 {
      return clip.durationSeconds
    }
    return 0
  }

  private func waitForNextRenderTick() async {
    await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
      if let prev = nextRenderContinuation {
        prev.resume()
      }
      nextRenderContinuation = cont
      // Guard against paused display links (e.g., backgrounded app) so capture never deadlocks.
      Task { @MainActor [weak self] in
        try? await Task.sleep(nanoseconds: 65_000_000)
        if let self, let pending = self.nextRenderContinuation {
          self.nextRenderContinuation = nil
          pending.resume()
        }
      }
    }
  }

  private func captureARSnapshot(from view: ARView) async throws -> CGImage {
    try await withCheckedThrowingContinuation { (cont: CheckedContinuation<CGImage, Error>) in
      view.snapshot(saveToHDR: false) { image in
        if let cg = image?.cgImage {
          cont.resume(returning: cg)
        } else {
          cont.resume(throwing: SignExportError.snapshotFailed)
        }
      }
    }
  }

  func exportCurrentSign(
    options: SignExportOptions,
    onProgress: @MainActor @escaping (Double) -> Void
  ) async throws -> SignExportResult {
    #if os(iOS)
    guard !isLoading, requestedLoadID == nil, vrmEntity != nil, let arView else {
      throw SignExportError.stageUnavailable
    }
    let sourceDuration = currentSignDurationSeconds
    guard sourceDuration > 0 else {
      throw SignExportError.noPlayableMotion
    }

    let plan = SignExportCompositor.samplingPlan(
      sourceDurationSeconds: sourceDuration,
      speed: options.speed,
      format: options.format,
      fitForWhatsAppGIF: options.fitForWhatsAppGIF
    )
    SignMediaExporter.cleanupOldExports()
    let outputURL = SignMediaExporter.makeExportURL(caption: options.caption, format: options.format)

    // Snapshot live state and pause normal stepping during deterministic frame-by-frame capture.
    let savedElapsed = elapsed
    isExportCapturing = true
    arView.environment.background = .color(
      SignExportCompositor.stageBackgroundColor(isLightSurface: options.isLightSurface)
    )
    resetForearms()

    defer {
      arView.environment.background = .color(.clear)
      elapsed = savedElapsed
      resetForearms()
      isExportCapturing = false
      stepFrame(dt: 0)
    }

    let gifWriter: SignGIFStreamWriter?
    let mp4Writer: SignMP4StreamWriter?
    var stickerFrames: [CGImage]?
    switch options.format {
    case .whatsappSticker:
      gifWriter = nil
      mp4Writer = nil
      stickerFrames = []
      stickerFrames?.reserveCapacity(plan.frameCount)
    case .animatedGIF:
      gifWriter = try SignGIFStreamWriter(
        fileURL: outputURL, fps: options.format.fps, expectedFrameCount: plan.frameCount)
      mp4Writer = nil
    case .whatsappMP4:
      gifWriter = nil
      mp4Writer = try SignMP4StreamWriter(
        fileURL: outputURL, size: options.format.canvasSize, fps: options.format.fps)
    }

    let dt = 1.0 / Double(options.format.fps)
    do {
      for idx in 0..<plan.frameCount {
        try Task.checkCancellation()
        let sourceTime = min(sourceDuration, (Double(idx) / Double(options.format.fps)) * plan.effectiveRate)
        if let motion, motion.frameCount > 0 {
          let fps = Double(motion.ledger.start.fps)
          _ = applyMotionV3Pose(motion: motion, framePosition: sourceTime * fps, dt: dt)
        } else if let clip, clip.durationSeconds > 0 {
          elapsed = sourceTime
          applyCurrentPose(dt: dt, overrideProgress: min(1.0, max(0.0, sourceTime / clip.durationSeconds)))
        }
        await waitForNextRenderTick()
        let rawSnap = try await captureARSnapshot(from: arView)
        let composed: CGImage?
        if options.format == .whatsappSticker {
          composed = SignExportCompositor.composeStickerFrame(
            avatarSnapshot: rawSnap,
            caption: options.caption,
            includeCaption: options.includeCaption,
            isLightSurface: options.isLightSurface
          )
        } else {
          composed = SignExportCompositor.composeCardFrame(
            avatarSnapshot: rawSnap,
            canvasSize: options.format.canvasSize,
            caption: options.caption,
            languageBadge: options.languageBadge,
            includeCaption: options.includeCaption,
            isLightSurface: options.isLightSurface
          )
        }
        guard let composed else {
          throw SignExportError.frameAppendFailed
        }
        if let gifWriter {
          gifWriter.append(frame: composed)
        } else if let mp4Writer {
          try await mp4Writer.append(frame: composed)
        } else {
          stickerFrames?.append(composed)
        }
        let captureWeight = options.format == .whatsappSticker ? 0.85 : 1.0
        onProgress((Double(idx + 1) / Double(plan.frameCount)) * captureWeight)
      }

      let byteSize: Int64
      if let gifWriter {
        byteSize = try gifWriter.finalize()
      } else if let mp4Writer {
        byteSize = try await mp4Writer.finalize()
      } else if let frames = stickerFrames {
        let webpData = try AnimatedWebPEncoder.encode(frames: frames, fps: options.format.fps)
        try webpData.write(to: outputURL, options: .atomic)
        onProgress(1.0)
        byteSize = Int64(webpData.count)
      } else {
        throw SignExportError.writerInitFailed("No writer")
      }
      return SignExportResult(
        fileURL: outputURL,
        format: options.format,
        durationSeconds: plan.outputDuration,
        frameCount: plan.frameCount,
        fileSizeBytes: byteSize
      )
    } catch {
      mp4Writer?.cancel()
      try? FileManager.default.removeItem(at: outputURL)
      if error is CancellationError {
        throw SignExportError.cancelled
      }
      throw error
    }
    #else
    throw SignExportError.stageUnavailable
    #endif
  }

  private func updateCameraTransform(force: Bool = false, dt: TimeInterval = 0) {
    guard let cameraEntity else { return }
    orbit.advance(dt: dt)
    let pose = orbit.pose
    guard force || appliedPose != pose else { return }
    let yawChanged = force || appliedPose?.x != pose.x
    appliedPose = pose
    let radians = pose.x * .pi / 180
    let yaw = simd_quatf(angle: radians, axis: [0, 1, 0])
    let pitch = pose.y * .pi / 180
    // The hands span the most screen width at three-quarter angles. Ease out
    // slightly there and track the signing space ahead of the chest at profile.
    let spread = sin(2 * radians)
    let radius = cameraRadius * (1 + 0.18 * spread * spread) / pose.z
    let focus = cameraTarget + yaw.act([-0.66 * sin(radians), -0.45 * max(0, pose.z - 1), 0])
    activeCameraPosition = focus + yaw.act([0, radius * sin(pitch) + 0.04, radius * cos(pitch)])
    cameraEntity.look(at: focus, from: activeCameraPosition, relativeTo: stageAnchor)

    // Keep the key, fill and edge lights camera-relative at both profiles.
    if yawChanged {
      lightRig.orientation = yaw
      let profile = StudioLightingProfile.profile(isLightSurface: isLightSurface)
      vrmEntity?.setMToonLightDirection(yaw.act(profile.keyDirection))
    }
  }

  func syncInput(
    clip: CanonicalClip?,
    motion: MotionPlayback?,
    playbackToken: UUID?,
    speed: PlaybackSpeed,
    isLightSurface: Bool,
    loopMotionV3: Bool,
    isPlaying: Binding<Bool>,
    progress: Binding<Double>,
    onReady: @escaping @MainActor (UUID) -> Void,
    onFinish: @escaping @MainActor (UUID, PlaybackFinishReason) -> Void
  ) {
    self.clip = clip
    self.speed = speed
    self.isLightSurface = isLightSurface
    self.loopMotionV3 = loopMotionV3
    self.isPlayingBinding = isPlaying
    self.progressBinding = progress
    applyStudioLighting(isLight: isLightSurface)

    self.onReady = onReady
    self.onFinish = onFinish
    if clock.bind(playbackToken) {
      readyGeneration = nil
      finishedGeneration = nil
      v3RootRef = nil
      // Smoothly crossfade from the avatar's current live pose into the incoming 3D sign clip
      // instead of resetting bones to T-pose (zero jarring flash during chained playback).
      if motion != nil, let v3Rig, !isExportCapturing, !UIAccessibility.isReduceMotionEnabled {
        var snapshot = [Int: simd_quatf]()
        snapshot.reserveCapacity(v3Rig.bound.count)
        for bone in v3Rig.bound where bone.wireIndex != 22 && bone.wireIndex != 23 {
          snapshot[bone.wireIndex] = bone.entity.transform.rotation
        }
        transitionFromRotations = snapshot
        transitionElapsed = 0
      } else {
        transitionFromRotations.removeAll(keepingCapacity: true)
        transitionElapsed = transitionDuration
        // applyCurrentPose resets the rig and applies the next pose in the same frame.
      }
      resetForearms()
      poseWindow = nil
    }
    self.motion = motion
  }

  func loadAvatar(customURL: URL?, avatar: SignerAvatar, stageRig: StageRig?) async {
    let requestID = UUID()
    requestedLoadID = requestID
    defer {
      if requestedLoadID == requestID { requestedLoadID = nil }
    }
    // Keep the current rig signing throughout I/O, parsing and GPU resource creation.
    isLoading = vrmEntity == nil
    guard let url = stageRig?.url ?? customURL ?? avatar.modelURL else {
      settleLoadFailure(requestID)
      return
    }
    guard stageRig != nil || customURL != nil || installedBundleURL != url else { return }

    do {
      let (vrm, digest) = try await Self.readModel(at: url)
      guard requestedLoadID == requestID, !Task.isCancelled else { return }
      let loader = VRMEntityLoader(vrm: vrm, maxTextureDimension: 1024)
      let entity = try await loader.loadEntity()
      guard requestedLoadID == requestID, !Task.isCancelled else { return }
      let anatomy = entity.humanoid
      let count = RigCapabilityManifest.wireBones.filter { anatomy.node(for: $0) != nil }.count
      let hasJaw = anatomy.node(for: .jaw) != nil
      var manifests = RigCapabilityManifest.builtIn
      if let registryURL = Bundle.main.url(forResource: "OpenDeafRigCapabilities", withExtension: "json"),
         let registry = try? JSONDecoder().decode([RigCapabilityManifest].self, from: Data(contentsOf: registryURL)) {
        manifests = registry + manifests
      }
      if let stageRig { manifests = [stageRig.manifest] }
      guard let manifest = RigCapabilityManifest.verified(
        digest: digest, boundCount: count, hasJaw: hasJaw, manifests: manifests)
      else {
        settleLoadFailure(requestID)
        return
      }

      entity.isAutomaticUpdateEnabled = false
      calibrateStudioMaterials(on: entity)
      if vrmEntity != nil, let arView, !clock.isOccluded, !UIAccessibility.isReduceMotionEnabled,
         let snapshot = try? await captureARSnapshot(from: arView) {
        guard requestedLoadID == requestID, !Task.isCancelled else { return }
        // Fade a single rendered frame, so the outgoing skeleton can be released immediately.
        let cover = UIImageView(image: UIImage(cgImage: snapshot))
        cover.frame = arView.bounds
        cover.autoresizingMask = [.flexibleWidth, .flexibleHeight]
        arView.addSubview(cover)
        UIView.animate(withDuration: 0.18, animations: { cover.alpha = 0 }) { _ in
          cover.removeFromSuperview()
        }
      }
      guard requestedLoadID == requestID, !Task.isCancelled else { return }
      installedBundleURL = customURL == nil && stageRig == nil ? url : nil
      vrmEntity?.removeFromParent()
      ownedExpressions.removeAll()
      installedManifest = manifest
      avatarRoot.transform = .identity
      avatarRoot.orientation =
        entity.frontDirection.z < 0
        ? simd_quatf(angle: .pi, axis: SIMD3<Float>(0, 1, 0))
        : simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
      avatarRoot.addChild(entity)

      // Scale & anchor shoulder center to stage origin (0, 0, 0) with shoulder span = 1.0.
      if let lSh = entity.humanoid.node(for: .leftUpperArm),
        let rSh = entity.humanoid.node(for: .rightUpperArm)
      {
        let lPos = lSh.position(relativeTo: stageAnchor)
        let rPos = rSh.position(relativeTo: stageAnchor)
        let shoulderWidth = max(0.15, simd_length(lPos - rPos))
        let scale = 1.0 / shoulderWidth
        avatarRoot.scale = SIMD3<Float>(repeating: scale)
        let mid = (lSh.position(relativeTo: stageAnchor) + rSh.position(relativeTo: stageAnchor)) * 0.5
        avatarRoot.position = -mid
      }

      let profile = StudioLightingProfile.profile(isLightSurface: isLightSurface)
      entity.setMToonLighting(
        direction: lightRig.orientation.act(profile.keyDirection),
        color: profile.keyColor,
        ambient: profile.mtoonAmbient)
      entity.lookAtTarget = nil
      entity.resetSpringBones()

      vrmEntity = entity
      // Capture both v3 bind-frame rig and legacy v1 rig cleanly in untouched bind T-pose.
      v3Rig = captureV3Rig(from: entity)
      rig = captureRig(from: entity)
      // Forearm twist history, cached source frames, clocks and generation IDs
      // belong to the motion stream. Only the destination rig has changed.
      v3RootRef = nil
      stageOwnsEyeOrientation = false
      lastRenderedClipID = nil
      lastRenderedProgress = -1
      entity.lookAtTarget = .position(activeCameraPosition)
      isLoading = false
      loadFailed = false
      // Snapshots belong to the previous rig. Give a newly loaded signer a natural
      // resting pose even when the stream has started but its first frames are pending.
      transitionFromRotations.removeAll(keepingCapacity: true)
      if motion?.frameCount == 0 { applyCurrentPose(dt: 0) }
      stepFrame(dt: 0)
    } catch {
      guard !Task.isCancelled else { return }
      settleLoadFailure(requestID)
    }
  }

  nonisolated private static func readModel(at url: URL) async throws -> (VRM, String) {
    let bytes = try Data(contentsOf: url, options: .mappedIfSafe)
    let digest = SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
    try Task.checkCancellation()
    return (try VRM(data: bytes, rootDirectory: url.deletingLastPathComponent()), digest)
  }

  private func settleLoadFailure(_ requestID: UUID) {
    guard requestedLoadID == requestID else { return }
    isLoading = false
    loadFailed = vrmEntity == nil
  }

  private func resetForearms() {
    forearms = [.init(), .init()]
    forearmIndex = nil
    previousTwist = .zero
    currentTwist = .zero
  }

  /// Captures exact bind-frame `P_j = L_j * W_j^-1 * C_a^-1` and `S_j = C_j * W_j` constants
  /// across all present humanoid bones, cancelling unposed helper nodes (`LeftFingerBase`/`RightFingerBase`)
  /// and dynamically calibrating the avatar's thumb bind axis (`45°` on `OpenDeafHuman.vrm`) to canonical `36.87°`.
  private func captureV3Rig(from entity: VRMEntity) -> CapturedV3Rig {
    let h = entity.humanoid
    let ident = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)

    var present = [Int: Entity]()
    for i in 0..<55 {
      if let node = h.node(for: RigCapabilityManifest.wireBones[i]) {
        present[i] = node
      }
    }

    var thumbCal = [Int: simd_quatf]()
    for (isLeft, indices) in [(true, [25, 26, 27]), (false, [40, 41, 42])] {
      let n0 = present[indices[0]]
      let n1 = present[indices[1]]
      let n2 = present[indices[2]]
      let vec: SIMD3<Float>?
      if let n0, let n1 {
        vec = n1.position(relativeTo: stageAnchor) - n0.position(relativeTo: stageAnchor)
      } else if let n1, let n2 {
        vec = n2.position(relativeTo: stageAnchor) - n1.position(relativeTo: stageAnchor)
      } else {
        vec = nil
      }
      if let vec, simd_length_squared(vec) > 1e-8 {
        let cal = MotionWireV3.thumbCalibrationQuaternion(avatarThumbDir: vec, isLeft: isLeft)
        for idx in indices { thumbCal[idx] = cal }
      }
    }

    var bound = [BoundV3Bone]()
    bound.reserveCapacity(present.count)
    for i in 0..<55 {
      guard let node = present[i] else { continue }
      var missing = [Int]()
      var p = MotionWireV3.parentIndices[i]
      while p >= 0 && present[p] == nil {
        missing.append(p)
        p = MotionWireV3.parentIndices[p]
      }
      missing.reverse()
      let L = simd_normalize(node.transform.rotation)
      let W = simd_normalize(node.orientation(relativeTo: stageAnchor))
      let Ca = (p >= 0 ? thumbCal[p] : nil) ?? ident
      let Cj = thumbCal[i] ?? ident
      let (preQuat, postQuat) = MotionWireV3.prePostBindQuaternions(
        restLocal: L, restStage: W, parentCal: Ca, boneCal: Cj)
      bound.append(
        BoundV3Bone(
          wireIndex: i,
          entity: node,
          restLocal: L,
          preQuat: preQuat,
          postQuat: postQuat,
          missingAncestors: missing))
    }

    let hipsNode = present[0]
    let hipsRestPos = hipsNode?.position ?? .zero
    let hipsParentStageInv: simd_quatf
    var hipsRootScale: Float = 1.0
    if let hipsParent = hipsNode?.parent {
      hipsParentStageInv = simd_normalize(hipsParent.orientation(relativeTo: stageAnchor)).inverse
      if let lUp = present[7], let rUp = present[11] {
        let avatarSw = simd_length(
          lUp.position(relativeTo: hipsParent) - rUp.position(relativeTo: hipsParent))
        if avatarSw > 1e-4 {
          hipsRootScale = avatarSw / 0.36
        }
      }
    } else {
      hipsParentStageInv = ident
    }

    return CapturedV3Rig(
      bound: bound,
      boundByWire: Dictionary(uniqueKeysWithValues: bound.map { ($0.wireIndex, $0) }),
      allEntities: bound.map(\.entity),
      hipsNode: hipsNode,
      hipsRestPos: hipsRestPos,
      hipsParentStageInv: hipsParentStageInv,
      hipsRootScale: hipsRootScale)
  }

  private func resetV3BonesToBind() {
    guard let v3Rig else { return }
    vrmEntity?.lookAtTarget = nil
    stageOwnsEyeOrientation = false
    for b in v3Rig.bound {
      b.entity.transform.rotation = b.restLocal
    }
    if let hips = v3Rig.hipsNode {
      hips.position = v3Rig.hipsRestPos
    }
    v3RootRef = nil
  }

  private func captureRig(from entity: VRMEntity) -> CapturedRig {
    let h = entity.humanoid
    var posed = [Entity]()

    func captureBone(
      _ bone: HumanoidBone, child: HumanoidBone?, fallbackDir: SIMD3<Float>
    ) -> BoneRest? {
      guard let node = h.node(for: bone) else { return nil }
      posed.append(node)
      let rot = node.orientation(relativeTo: stageAnchor)
      let dir: SIMD3<Float>
      if let child, let cNode = h.node(for: child) {
        let delta = cNode.position(relativeTo: stageAnchor) - node.position(relativeTo: stageAnchor)
        dir = simd_length_squared(delta) > 1e-6 ? simd_normalize(delta) : simd_normalize(fallbackDir)
      } else {
        dir = simd_normalize(fallbackDir)
      }
      return BoneRest(entity: node, restStageRot: rot, restStageDir: dir)
    }

    func capturePalm(left: Bool) -> PalmRest? {
      let sidePrefix = left ? "left" : "right"
      let outward = SIMD3<Float>(left ? 1 : -1, 0, 0)
      let handBone: HumanoidBone = left ? .leftHand : .rightHand
      guard let hand = h.node(for: handBone) else { return nil }
      posed.append(hand)
      let handRot = hand.orientation(relativeTo: stageAnchor)

      func nodeNamed(_ suffix: String) -> Entity? {
        guard let b = HumanoidBone(rawValue: sidePrefix + suffix) else { return nil }
        return h.node(for: b)
      }

      let idxKnuckle = nodeNamed("IndexProximal")
      let midKnuckle = nodeNamed("MiddleProximal")
      let litKnuckle = nodeNamed("LittleProximal")
      let basisInv: simd_quatf
      if let idxKnuckle, let midKnuckle, let litKnuckle,
        let b = palmBasis(
          wrist: hand.position(relativeTo: stageAnchor),
          index: idxKnuckle.position(relativeTo: stageAnchor),
          middle: midKnuckle.position(relativeTo: stageAnchor),
          pinky: litKnuckle.position(relativeTo: stageAnchor))
      {
        basisInv = b.inverse
      } else {
        basisInv = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
      }

      let fingerNames = ["Thumb", "Index", "Middle", "Ring", "Little"]
      var resetList: [(Entity, simd_quatf)] = [(hand, hand.transform.rotation)]
      var capturedFingers = [[BoneRest?]]()

      for finger in fingerNames {
        let suffixes =
          finger == "Thumb"
          ? ["Metacarpal", "Proximal", "Distal"]
          : ["Proximal", "Intermediate", "Distal"]
        let tipFallback: SIMD3<Float>
        if let prev = nodeNamed(finger + suffixes[1]), let last = nodeNamed(finger + suffixes[2]) {
          let d = last.position(relativeTo: stageAnchor) - prev.position(relativeTo: stageAnchor)
          tipFallback = simd_length_squared(d) > 1e-6 ? simd_normalize(d) : outward
        } else {
          tipFallback = outward
        }

        var segments = [BoneRest?]()
        for idx in 0..<3 {
          let curBone = HumanoidBone(rawValue: sidePrefix + finger + suffixes[idx])
          let nextBone = idx < 2 ? HumanoidBone(rawValue: sidePrefix + finger + suffixes[idx + 1]) : nil
          if let cb = curBone, let node = h.node(for: cb) {
            resetList.append((node, node.transform.rotation))
          }
          segments.append(
            curBone.flatMap { captureBone($0, child: nextBone, fallbackDir: tipFallback) })
        }
        capturedFingers.append(segments)
      }

      return PalmRest(
        hand: hand, restHandRot: handRot, restPalmBasisInv: basisInv,
        fingerReset: resetList, fingers: capturedFingers)
    }

    let spine = captureBone(.spine, child: .chest, fallbackDir: SIMD3(0, 1, 0))
    let chest = captureBone(.chest, child: .neck, fallbackDir: SIMD3(0, 1, 0))
    let neck = captureBone(.neck, child: .head, fallbackDir: SIMD3(0, 1, 0))
    let head = captureBone(.head, child: nil, fallbackDir: SIMD3(0, 1, 0))
    let hips = captureBone(.hips, child: .spine, fallbackDir: SIMD3(0, 1, 0))

    let lSh = captureBone(.leftShoulder, child: .leftUpperArm, fallbackDir: SIMD3(1, 0, 0))
    let rSh = captureBone(.rightShoulder, child: .rightUpperArm, fallbackDir: SIMD3(-1, 0, 0))
    let lUp = captureBone(.leftUpperArm, child: .leftLowerArm, fallbackDir: SIMD3(1, 0, 0))
    let rUp = captureBone(.rightUpperArm, child: .rightLowerArm, fallbackDir: SIMD3(-1, 0, 0))
    let lLo = captureBone(.leftLowerArm, child: .leftHand, fallbackDir: SIMD3(1, 0, 0))
    let rLo = captureBone(.rightLowerArm, child: .rightHand, fallbackDir: SIMD3(-1, 0, 0))

    let measuredArmLengths: MotionRefiner.ArmLengths?
    if let lu = h.node(for: .leftUpperArm), let ll = h.node(for: .leftLowerArm), let lh = h.node(for: .leftHand),
      let ru = h.node(for: .rightUpperArm), let rl = h.node(for: .rightLowerArm), let rh = h.node(for: .rightHand)
    {
      let lUpLen = simd_length(ll.position(relativeTo: stageAnchor) - lu.position(relativeTo: stageAnchor))
      let lLoLen = simd_length(lh.position(relativeTo: stageAnchor) - ll.position(relativeTo: stageAnchor))
      let rUpLen = simd_length(rl.position(relativeTo: stageAnchor) - ru.position(relativeTo: stageAnchor))
      let rLoLen = simd_length(rh.position(relativeTo: stageAnchor) - rl.position(relativeTo: stageAnchor))
      measuredArmLengths = MotionRefiner.ArmLengths(
        leftUpper: lUpLen, leftLower: lLoLen, rightUpper: rUpLen, rightLower: rLoLen)
    } else {
      measuredArmLengths = nil
    }

    return CapturedRig(
      availableExpressions: Set(entity.availableExpressions.map(\.key)),
      hips: hips,
      spine: spine,
      chest: chest,
      neck: neck,
      head: head,
      shoulders: [lSh, rSh],
      upperArms: [lUp, rUp],
      lowerArms: [lLo, rLo],
      palms: [capturePalm(left: true), capturePalm(left: false)],
      armLengths: measuredArmLengths,
      allPosedEntities: posed)
  }

  private func stepFrame(dt rawDelta: TimeInterval) {
    guard !clock.isOccluded else { return }
    let dt = rawDelta.isFinite ? min(0.05, max(0, rawDelta)) : 0
    if let cont = nextRenderContinuation {
      nextRenderContinuation = nil
      cont.resume()
    }
    if isExportCapturing { return }
    guard !isLoading, (updateSub != nil || contentUpdateSub != nil) else { return }
    guard vrmEntity != nil, rig != nil, v3Rig != nil else {
      if let motion, finishedGeneration != motion.generation {
        finishedGeneration = motion.generation
        onFinish(motion.generation, .initialEntityUnavailable)
      }
      return
    }
    elapsed += max(0, dt)
    updateCameraTransform(dt: dt)
    let isActivelySigning = isPlayingBinding?.wrappedValue == true
    let targetIdleBlend: Float = isActivelySigning ? 0.0 : 1.0
    let blendRate = Float(1.0 - exp(-12.0 * min(0.1, max(0, dt))))
    idleBreathBlend += (targetIdleBlend - idleBreathBlend) * (dt > 0 ? blendRate : 1.0)
    if let motion {
      guard motion.frameCount > 0 else {
        // Hold current natural pose gently while waiting for the first streamed chunk (never flash T-pose).
        vrmEntity?.update(deltaTime: dt)
        return
      }
      let fps = Double(motion.ledger.start.fps)
      let duration = Double(motion.frameCount) / fps
      let previous = clock.time
      clock.advance(dt: dt, speed: speed.rawValue, duration: duration, playing: isActivelySigning,
                    final: motion.final, frameInterval: 1 / fps, loop: loopMotionV3)
      if clock.time < previous { resetForearms() }
      guard applyMotionV3Pose(motion: motion, framePosition: clock.time * fps, dt: dt) else {
        if finishedGeneration != motion.generation {
          finishedGeneration = motion.generation
          onFinish(motion.generation, .initialEntityUnavailable)
        }
        return
      }
      reportDisplay(generation: motion.generation, duration: duration, previous: previous)
      return
    }

    if let clip, clip.durationSeconds > 0, let token = clock.token {
      let previous = clock.time
      clock.advance(dt: dt, speed: speed.rawValue, duration: clip.durationSeconds, playing: isActivelySigning)
      applyCurrentPose(dt: dt, overrideProgress: clock.time / clip.durationSeconds)
      reportDisplay(generation: token, duration: clip.durationSeconds, previous: previous)
      return
    }
    // Standalone studio previews have a user-controlled scrubber and no queue session.
    if let clip, clip.durationSeconds > 0, isActivelySigning {
      let current = progressBinding?.wrappedValue ?? 0
      let next = min(1, current + dt * speed.rawValue / clip.durationSeconds)
      progressBinding?.wrappedValue = next
      applyCurrentPose(dt: dt, overrideProgress: next)
      if next >= 1 { isPlayingBinding?.wrappedValue = false }
      return
    }
    applyCurrentPose(dt: dt)
  }

  private func reportDisplay(generation: UUID, duration: Double, previous: Double) {
    guard finishedGeneration != generation else { return }
    if readyGeneration != generation {
      readyGeneration = generation
      onReady(generation)
    }
    if clock.completed {
      finishedGeneration = generation
      onFinish(generation, .displayedEnd)
    } else if clock.time != previous {
      progressBinding?.wrappedValue = clock.time / duration
    }
  }

  private func committedFrame(_ index: Int, ledger: MotionStreamLedger) -> MotionWireV3.Frame? {
    if let poseWindow {
      if poseWindow.firstIndex == index { return poseWindow.first }
      if poseWindow.lastIndex == index { return poseWindow.last }
    }
    return ledger.frame(at: index)
  }

  private func rotation(_ frame: MotionWireV3.Frame, bone: Int) -> simd_quatf? {
    guard frame.boneMask & (UInt64(1) << bone) != 0, let matrix = try? frame.rotations[bone].matrix()
    else { return nil }
    return simd_normalize(simd_quatf(simd_float3x3(
      SIMD3<Float>(matrix.columns.0), SIMD3<Float>(matrix.columns.1), SIMD3<Float>(matrix.columns.2))))
  }

  private func forearmTwist(
    ledger: MotionStreamLedger, first: Int, last: Int, fraction: Float
  ) -> SIMD2<Float> {
    let start = (forearmIndex ?? (first - 1)) + 1
    if start <= last {
      for index in start...last {
        guard let frame = committedFrame(index, ledger: ledger) else { resetForearms(); return .zero }
        let provenance = ledger.revision(at: index).flatMap { ledger.provenance[$0] }
        previousTwist = currentTwist
        for (side, pair) in [(8, 9), (12, 13)].enumerated() {
          let lowerSupported = frame.boneMask & (UInt64(1) << pair.0) != 0
          let wrist = lowerSupported ? rotation(frame, bone: pair.1) : nil
          currentTwist[side] = forearms[side].observe(wrist, owner: provenance?.forearmTwistOwner[side] ?? .renderer)
        }
        forearmIndex = index
      }
    }
    return first == last ? currentTwist : previousTwist + (currentTwist - previousTwist) * fraction
  }

  private func applyMotionV3Pose(motion: MotionPlayback, framePosition: Double, dt: TimeInterval) -> Bool {
    guard let entity = vrmEntity, let v3Rig, let rig, let manifest = installedManifest else { return false }
    if activeDriver != .v3 {
      activeDriver = .v3
      if transitionFromRotations.isEmpty {
        resetV3BonesToBind()
      }
    }
    let ledger = motion.ledger
    let exactPos = min(Double(motion.frameCount - 1), max(0, framePosition))
    let i0 = Int(floor(exactPos))
    let i1 = min(i0 + 1, motion.frameCount - 1)
    let frac = exactPos - Double(i0)
    guard let first = committedFrame(i0, ledger: ledger), let last = committedFrame(i1, ledger: ledger)
    else { return false }
    poseWindow = (i0, first, i1, last)
    let selected = frac < 0.5 ? i0 : i1
    let provenance = ledger.revision(at: selected).flatMap { ledger.provenance[$0] }
    let revisionChanged = ledger.revision(at: i0) != ledger.revision(at: i1)
    let frame = revisionChanged ? (selected == i0 ? first : last)
      : (frac > 1e-6 ? MotionWireV3.interpolateFrame(first, last, t: frac) : first)

    let ident = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
    var D = [simd_quatf](repeating: ident, count: 55)
    for i in 0..<55 { D[i] = rotation(frame, bone: i) ?? ident }
    let twistFraction = revisionChanged ? Float(selected == i0 ? 0 : 1) : Float(frac)
    let inferredTwist = forearmTwist(ledger: ledger, first: i0, last: i1, fraction: twistFraction)
    for (side, pair) in [(8, 9), (12, 13)].enumerated() {
      guard (provenance?.forearmTwistOwner[side] ?? .renderer) == .renderer,
        frame.boneMask & (UInt64(1) << pair.0) != 0, frame.boneMask & (UInt64(1) << pair.1) != 0
      else { continue }
      let split = MotionWireV3.redistributeForearmTwist(lower: D[pair.0], hand: D[pair.1], angle: inferredTwist[side])
      D[pair.0] = split.lower
      D[pair.1] = split.hand
    }

    if let calibration = manifest.pinchCalibrations {
      for side in 0..<2 {
        MotionWireV3.retargetPinch(frame: frame, rotations: &D, side: side, provenance: provenance,
                                 calibrationVersion: manifest.calibrationVersion, calibration: calibration)
      }
    }

    let stageOwnsEyes = MotionWireV3.stageOwnsEyes(boneMask: frame.boneMask, faceMask: frame.faceMask)
    updateEyeOwner(stageOwnsEyes, entity: entity, rig: v3Rig)

    if let hips = v3Rig.hipsNode {
      if v3RootRef == nil, let anchor = ledger.frame(at: 0) {
        v3RootRef = anchor.root
        rootSupport = ledger.revision(at: 0).flatMap { ledger.provenance[$0]?.rootAxisSupport }
          ?? Array(repeating: anchor.boneMask & 1 != 0, count: 3)
      }
      let supported = provenance?.rootAxisSupport ?? Array(repeating: frame.boneMask & 1 != 0, count: 3)
      var delta = SIMD3<Float>.zero
      if let ref = v3RootRef {
        // Keep seated/waist-up signing avatar framed cleanly (prevent OOD vertical root sink off-screen).
        let axisLimits = SIMD3<Float>(0.06, 0.025, 0.05)
        for axis in 0..<3 where supported[axis] && rootSupport[axis] {
          let limit = axisLimits[axis]
          delta[axis] = min(limit, max(-limit, frame.root[axis] - ref[axis]))
        }
      }
      hips.position = v3Rig.hipsRestPos + v3Rig.hipsParentStageInv.act(delta * v3Rig.hipsRootScale)
    }

    // Prevent extreme out-of-distribution hips/spine forward fold from dropping head out of portrait frame.
    for (boneIdx, maxRad) in [(0, Float(0.314)), (1, Float(0.419))] {
      var q = D[boneIdx]
      if q.real < 0 { q = -q }
      let angle = 2 * acos(min(1, max(-1, q.real)))
      if angle > maxRad, simd_length_squared(q.imag) > 1e-8 {
        D[boneIdx] = simd_quatf(angle: maxRad, axis: simd_normalize(q.imag))
      }
    }

    let observedJaw = frame.boneMask & (1 << 24) != 0
    if manifest.jawDriverMode == .articulated && (!observedJaw || provenance?.sourceJawEncoding == .scalarDerived) {
      let scalar: Float
      if frame.faceMask & (1 << 24) != 0 {
        scalar = Float(frame.face[24])
      } else if observedJaw, let gain = provenance?.sourceJawGainRad {
        scalar = MotionWireV3.jawFallbackWeights(from: D[24], sourceGain: gain).jawOpen
      } else {
        scalar = 0
      }
      D[24] = simd_quatf(angle: scalar * manifest.destinationJawGainRad, axis: SIMD3(1, 0, 0))
    }

    if clock.completed, !isExportCapturing {
      D[24] = simd_slerp(D[24], ident, Float(clock.relaxation))
    }

    // Subtle idle chest breathing micro-motion ONLY when paused/resting (strictly 0 during active signing/export).
    if !isExportCapturing {
      let idlePitch = StudioMicroMotion.idleBreathingPitchRad(at: elapsed, idleBlend: idleBreathBlend)
      if abs(idlePitch) > 1e-5 {
        D[2] = simd_normalize(D[2] * simd_quatf(angle: idlePitch, axis: SIMD3<Float>(1, 0, 0)))
      }
    }

    let isCrossfading =
      !isExportCapturing && !transitionFromRotations.isEmpty && transitionElapsed < transitionDuration
    let crossfadeAlpha: Float
    if isCrossfading {
      let u = Float(min(1.0, max(0.0, transitionElapsed / transitionDuration)))
      crossfadeAlpha = u * u * (3 - 2 * u)
    } else {
      crossfadeAlpha = 1
    }

    for bone in v3Rig.bound where bone.wireIndex != 22 && bone.wireIndex != 23 {
      var delta = ident
      for ancestor in bone.missingAncestors { delta *= D[ancestor] }
      let target = simd_normalize(bone.preQuat * delta * D[bone.wireIndex] * bone.postQuat)
      if isCrossfading, let prev = transitionFromRotations[bone.wireIndex] {
        bone.entity.transform.rotation = simd_normalize(simd_slerp(prev, target, crossfadeAlpha))
      } else {
        bone.entity.transform.rotation = target
      }
    }

    if isCrossfading {
      transitionElapsed += max(1.0 / 120.0, dt)
      if transitionElapsed >= transitionDuration {
        transitionFromRotations.removeAll(keepingCapacity: true)
      }
    }

    if stageOwnsEyes {
      let leftEye = v3Rig.boundByWire[22]?.entity.position(relativeTo: stageAnchor)
      let rightEye = v3Rig.boundByWire[23]?.entity.position(relativeTo: stageAnchor)
      let left = leftEye ?? rightEye ?? SIMD3<Float>.zero
      let right = rightEye ?? left
      let midpoint = (left + right) * Float(0.5)
      let toCamera = activeCameraPosition - midpoint
      let distance = simd_length(toCamera)
      let minimumDistance: Float = 0.35 / 0.36
      var target = activeCameraPosition
      if distance > 1e-5 {
        target = midpoint + (toCamera / distance) * max(minimumDistance, distance)
      }
      for side in 0..<2 {
        guard let bone = v3Rig.boundByWire[22 + side] else { continue }
        let inferred = inferredEyeDirection(frame: frame, side: side) ?? (
          bone.entity.parent?.orientation(relativeTo: stageAnchor).inverse.act(
            target - bone.entity.position(relativeTo: stageAnchor)) ?? SIMD3(0, 0, 1))
        let observed = rotation(frame, bone: bone.wireIndex)
        let derived = provenance?.perEyeSource[side] == .derivedListing
        let opticalAxis = observed?.act(SIMD3<Float>(0, 0, 1))
        let delta = MotionWireV3.eyeDelta(observed: derived ? nil : observed,
                                          inferredDirection: derived ? (opticalAxis ?? inferred) : inferred)
        bone.entity.transform.rotation = simd_normalize(bone.preQuat * delta * bone.postQuat)
      }
    }

    applyExpressionsV3(on: entity, frame: frame, jawDelta: D[24], manifest: manifest,
                       source: provenance, stageOwnsEyes: stageOwnsEyes, available: rig.availableExpressions)
    entity.invalidateSkinPose()
    entity.update(deltaTime: dt)
    return true
  }

  private func updateEyeOwner(_ stageOwnsEyes: Bool, entity: VRMEntity, rig: CapturedV3Rig) {
    if stageOwnsEyes {
      if entity.lookAtTarget != nil { entity.lookAtTarget = nil }
    } else {
      if stageOwnsEyeOrientation {
        for index in [22, 23] {
          if let eye = rig.boundByWire[index] { eye.entity.transform.rotation = eye.restLocal }
        }
      }
      entity.lookAtTarget = .position(activeCameraPosition)
    }
    stageOwnsEyeOrientation = stageOwnsEyes
  }

  private func inferredEyeDirection(frame: MotionWireV3.Frame, side: Int) -> SIMD3<Float>? {
    let bits: UInt64 = 0x55 << (10 + side)
    guard frame.faceMask & bits != 0 else { return nil }
    func value(_ index: Int) -> Float {
      let slot = index + side
      return frame.faceMask & (UInt64(1) << slot) != 0 ? Float(frame.face[slot]) : 0
    }
    let yaw = (value(14) - value(12)) * (side == 0 ? 1 : -1) * Float.pi / 6
    let pitch = (value(16) - value(10)) * Float.pi / 9
    return SIMD3(sin(yaw) * cos(pitch), sin(pitch), cos(yaw) * cos(pitch))
  }

  private func applyExpressionsV3(
    on entity: VRMEntity,
    frame: MotionWireV3.Frame,
    jawDelta: simd_quatf,
    manifest: RigCapabilityManifest,
    source: MotionWireV3.ProvenanceMessage?,
    stageOwnsEyes: Bool,
    available: Set<ExpressionKey>
  ) {
    var weights = [ExpressionKey: CGFloat]()
    let isActivelySigning = isPlayingBinding?.wrappedValue == true || isExportCapturing
    let autoBlink = StudioMicroMotion.naturalBlinkWeight(at: elapsed)

    var arkit = [String: Float](minimumCapacity: arkitBlendshapeNames.count)
    for (i, name) in arkitBlendshapeNames.enumerated() {
      let obs = (frame.faceMask & (UInt64(1) << i)) != 0
      var w: Float = obs ? Float(min(1, max(0, frame.face[i]))) : 0
      if i == 8 || i == 9 {
        w = StudioMicroMotion.resolvedBlinkWeight(
          observedValue: w,
          faceMask: frame.faceMask,
          isActivelySigning: isActivelySigning,
          elapsed: elapsed
        )
      }
      if i == 51 && !manifest.supportsTongueOut { w = 0 }
      if stageOwnsEyes && (10...17).contains(i) && manifest.eyeLookMorphsAreResidual != true { w = 0 }
      arkit[name] = w
    }

    let sourceGain = source?.sourceJawGainRad ?? 0.25
    if manifest.jawDriverMode != .articulated, frame.boneMask & (1 << 24) != 0, sourceGain > 0 {
      let fallback = MotionWireV3.jawFallbackWeights(from: jawDelta, sourceGain: sourceGain)
      for (slot, name, weight) in [(24, "jawOpen", fallback.jawOpen),
                                  (23, "jawLeft", fallback.jawLeft), (25, "jawRight", fallback.jawRight)]
        where frame.faceMask & (UInt64(1) << slot) == 0 {
        arkit[name] = weight
      }
    }

    for (name, w) in arkit {
      let key = ExpressionKey.custom(name)
      if available.contains(key) {
        weights[key] = CGFloat(min(1, max(0, w)))
      }
    }

    // Suppress VRM gaze presets when eye bones own gaze so eye rotation is never double-applied.
    if stageOwnsEyes {
      for preset: ExpressionPreset in [.lookUp, .lookDown, .lookLeft, .lookRight] {
        let key = ExpressionKey.preset(preset)
        if available.contains(key) { weights[key] = 0 }
      }
    }

    // Preset fallbacks only when the corresponding custom ARKit channel is absent on the VRM.
    if MotionWireV3.allowsSyntheticBlink(faceMask: frame.faceMask),
       available.contains(.preset(.blink)),
       ![ExpressionKey.custom("eyeBlinkLeft"), .custom("eyeBlinkRight"),
         .preset(.blinkLeft), .preset(.blinkRight)].contains(where: available.contains) {
      weights[.preset(.blink)] = CGFloat(autoBlink)
    }
    let presetFallbacks: [(ExpressionPreset, [String], Float)] = [
      (.blinkLeft, ["eyeBlinkLeft"], arkit["eyeBlinkLeft"] ?? 0),
      (.blinkRight, ["eyeBlinkRight"], arkit["eyeBlinkRight"] ?? 0),
      (.aa, ["jawOpen"], (arkit["jawOpen"] ?? 0) * 0.75),
      (.ou, ["mouthPucker"], (arkit["mouthPucker"] ?? 0) * 0.7),
      (
        .happy, ["mouthSmileLeft", "mouthSmileRight"],
        ((arkit["mouthSmileLeft"] ?? 0) + (arkit["mouthSmileRight"] ?? 0)) * 0.5
      ),
      (.surprised, ["browInnerUp"], arkit["browInnerUp"] ?? 0),
      (
        .angry, ["browDownLeft", "browDownRight"],
        ((arkit["browDownLeft"] ?? 0) + (arkit["browDownRight"] ?? 0)) * 0.5
      ),
    ]
    for (preset, arkitNames, val) in presetFallbacks {
      let key = ExpressionKey.preset(preset)
      guard available.contains(key) else { continue }
      let drivenByCustom = arkitNames.contains { available.contains(.custom($0)) }
      if !drivenByCustom && (preset != .aa || manifest.jawDriverMode != .articulated) {
        weights[key] = CGFloat(min(1, max(0, val)))
      }
    }

    applyOwnedWeights(weights, to: entity)
  }

  private func applyOwnedWeights(_ weights: [ExpressionKey: CGFloat], to entity: VRMEntity) {
    var update = weights
    // Ease the *displayed* expression back to idle. Never edit the ledger or
    // soften a deliberate blink in a paused sign or an exported frame.
    if clock.completed, !isExportCapturing {
      let mix = CGFloat(clock.relaxation)
      let blink = CGFloat(StudioMicroMotion.naturalBlinkWeight(at: clock.restTime))
      for (key, weight) in weights {
        let target: CGFloat
        switch key {
        case .custom("eyeBlinkLeft"), .custom("eyeBlinkRight"), .preset(.blink), .preset(.blinkLeft), .preset(.blinkRight):
          target = blink
        case .custom("mouthSmileLeft"), .custom("mouthSmileRight"), .preset(.happy):
          target = 0.08
        default: target = 0
        }
        update[key] = weight + (target - weight) * mix
      }
    }
    let current = Set(update.keys)
    for key in ownedExpressions.subtracting(current) { update[key] = 0 }
    if !update.isEmpty { entity.setExpressions(update) }
    ownedExpressions = current
  }

  private func applyCurrentPose(dt: TimeInterval, overrideProgress: Double? = nil) {
    guard let entity = vrmEntity, let rig else { return }
    if activeDriver != .v1 {
      activeDriver = .v1
      resetV3BonesToBind()
    }
    let activeClip = clip ?? StarterClips.hello
    let pVal = overrideProgress ?? (clip == nil ? 0 : (progressBinding?.wrappedValue ?? 0))
    let timeMs = pVal * activeClip.durationSeconds * 1000
    lastRenderedClipID = activeClip.id
    lastRenderedProgress = pVal

    guard
      let frame = CanonicalPoseMath.interpolatePose(clip: activeClip, timeMs: timeMs),
      let rawPose = CanonicalPoseMath.rigPose(frame: frame, clip: activeClip)
    else { return }
    let pose = MotionRefiner.enforceBiomechanics(rawPose, armLengths: rig.armLengths)
    let b = pose.body

    // 1. Living breathing & subtle upper-body lean/twist toward active signing hand.
    let breathe = sin(Float(elapsed) * 1.45) * 0.014
    let swayYaw = max(-0.06, min(0.06, (b[10].z - b[11].z) * 0.09))
    if let spine = rig.spine {
      let breathRot =
        simd_quatf(angle: breathe, axis: SIMD3(1, 0, 0))
        * simd_quatf(angle: swayYaw * 0.45, axis: SIMD3(0, 1, 0))
      spine.entity.setOrientation(simd_normalize(breathRot * spine.restStageRot), relativeTo: stageAnchor)
    }
    if let chest = rig.chest {
      let chestRot =
        simd_quatf(angle: -breathe * 0.4, axis: SIMD3(1, 0, 0))
        * simd_quatf(angle: swayYaw * 0.55, axis: SIMD3(0, 1, 0))
      chest.entity.setOrientation(simd_normalize(chestRot * chest.restStageRot), relativeTo: stageAnchor)
    }

    // 2. Neck & head (neck takes 35% of head rotation for natural organic curvature).
    let headDelta = simd_normalize(pose.head)
    if let neck = rig.neck {
      let partialHead = simd_slerp(simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), headDelta, 0.35)
      neck.entity.setOrientation(simd_normalize(partialHead * neck.restStageRot), relativeTo: stageAnchor)
    }
    if let head = rig.head {
      head.entity.setOrientation(simd_normalize(headDelta * head.restStageRot), relativeTo: stageAnchor)
    }

    // 3. Shoulders, clavicles, elbow-aligned arms, wrist-clamped + 50/50 twist forearms,
    //    and strictly anatomical bind-frame fingers (zero corkscrew twist or flying fingers).
    for i in 0..<2 {
      let isLeft = (i == 0)
      if let sh = rig.shoulders[i] {
        let lift = max(0, min(1, (b[8 + i].y - b[6 + i].y + 0.35) * 1.1))
        let shrugAngle = (isLeft ? 1 : -1) * Float(0.09) * lift
        let shrugQuat = simd_quatf(angle: shrugAngle, axis: SIMD3(0, 0, 1))
        sh.entity.setOrientation(simd_normalize(shrugQuat * sh.restStageRot), relativeTo: stageAnchor)
      }
      let upperDir = b[8 + i] - b[6 + i]
      let lowerDir = b[10 + i] - b[8 + i]
      let points = isLeft ? pose.left : pose.right

      guard let palm = rig.palms[i] else {
        if let upper = rig.upperArms[i] { aim(upper, toward: upperDir) }
        if let lower = rig.lowerArms[i] { aim(lower, toward: lowerDir) }
        continue
      }
      guard let points, points.count == 21 else {
        if let upper = rig.upperArms[i] { aim(upper, toward: upperDir) }
        if let lower = rig.lowerArms[i] { aim(lower, toward: lowerDir) }
        for (node, restRot) in palm.fingerReset {
          node.transform.rotation = restRot
        }
        continue
      }

      let targetPalm = palmBasis(
        wrist: points[0], index: points[5], middle: points[9], pinky: points[17])
      let rawHandDelta = applyAnatomicalArmAndWrist(
        upper: rig.upperArms[i],
        lower: rig.lowerArms[i],
        palm: palm,
        upperDir: upperDir,
        lowerDir: lowerDir,
        targetPalmBasis: targetPalm,
        points: points,
        isLeft: isLeft)

      if let v3Rig {
        let deltas = MotionWireV3.extractAnatomicalFingerDeltas(
          points: points, isLeft: isLeft, handDelta: rawHandDelta)
        for (wireIdx, delta) in deltas {
          if let boundBone = v3Rig.boundByWire[wireIdx] {
            boundBone.entity.transform.rotation = simd_normalize(
              boundBone.preQuat * delta * boundBone.postQuat)
          }
        }
      } else {
        for fIdx in 0..<5 {
          for sIdx in 0..<3 {
            guard let bone = palm.fingers[fIdx][sIdx] else { continue }
            let baseIdx = 1 + fIdx * 4 + sIdx
            aim(bone, toward: points[baseIdx + 1] - points[baseIdx])
          }
        }
      }
    }

    // 4. ARKit 52 + VRM expressions + natural spontaneous blink.
    applyExpressions(on: entity, frame: frame, face: pose.face, available: rig.availableExpressions)
    entity.lookAtTarget = .position(activeCameraPosition)
    entity.invalidateSkinPose()
    entity.update(deltaTime: dt)
  }

  /// Aligns the upper arm with the anatomical elbow hinge plane, keeps forearm-to-elbow continuity,
  /// filters impossible 2D palm-backwards flips & resting-hip wrist bends, clamps wrist swing to
  /// physiological bounds (`<= 52°`), and distributes pronation/supination twist 50/50 across
  /// forearm and wrist. Returns the unclamped `rawHandDelta` matching `points` for finger decoding.
  private func applyAnatomicalArmAndWrist(
    upper: BoneRest?,
    lower: BoneRest?,
    palm: PalmRest,
    upperDir rawUpperDir: SIMD3<Float>,
    lowerDir rawLowerDir: SIMD3<Float>,
    targetPalmBasis: simd_quatf?,
    points: [SIMD3<Float>],
    isLeft: Bool
  ) -> simd_quatf {
    let ident = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
    let s: Float = isLeft ? 1 : -1
    let hasUpper = simd_length_squared(rawUpperDir) > 1e-6
    let hasLower = simd_length_squared(rawLowerDir) > 1e-6
    let uDir = hasUpper ? simd_normalize(rawUpperDir) : SIMD3<Float>(s, 0, 0)
    let lDir = hasLower ? simd_normalize(rawLowerDir) : uDir

    var uDelta = ident
    if let upper, hasUpper {
      let uSwing = quatFromTo(upper.restStageDir, uDir)
      uDelta = uSwing
      let bendCross = simd_cross(uDir, lDir)
      let bendSin = simd_length(bendCross)
      if bendSin > 0.12 {
        let targetBendNormal = bendCross / bendSin
        let restBendNormal = SIMD3<Float>(0, -s, 0)
        let curBendNormal = uSwing.act(restBendNormal)
        let cProj = curBendNormal - uDir * simd_dot(curBendNormal, uDir)
        let tProj = targetBendNormal - uDir * simd_dot(targetBendNormal, uDir)
        if simd_length_squared(cProj) > 1e-5 && simd_length_squared(tProj) > 1e-5 {
          let cN = simd_normalize(cProj)
          let tN = simd_normalize(tProj)
          let cosA = min(1, max(-1, simd_dot(cN, tN)))
          let sinA = simd_dot(uDir, simd_cross(cN, tN))
          let roll = min(1.48, max(-1.48, atan2(sinA, cosA)))
          let blend = min(1, max(0, (bendSin - 0.12) / 0.25))
          uDelta = simd_normalize(simd_quatf(angle: roll * blend, axis: uDir) * uSwing)
        }
      }
      upper.entity.setOrientation(simd_normalize(uDelta * upper.restStageRot), relativeTo: stageAnchor)
    }

    var loDelta = uDelta
    var loBaseStage = ident
    if let lower, hasLower {
      let elbowHinge = quatFromTo(uDir, lDir)
      loDelta = simd_normalize(elbowHinge * uDelta)
      loBaseStage = simd_normalize(loDelta * lower.restStageRot)
      lower.entity.setOrientation(loBaseStage, relativeTo: stageAnchor)
    }

    guard let targetPalmBasis else { return loDelta }
    let rawHandDelta = simd_normalize(targetPalmBasis * palm.restPalmBasisInv)

    // Guard against 2D DWPose palm-backwards flips: if the predicted hand axis points backwards
    // toward the elbow (`dot(palmForward, lDir) < 0.15`), smoothly realign the wrist to the forearm
    // while keeping forearm pronation/supination twist natural.
    var effectiveTargetHandDelta = rawHandDelta
    let rawPalmForward = points[9] - points[0]
    let palmForwardDot: Float =
      simd_length_squared(rawPalmForward) > 1e-6
      ? simd_dot(simd_normalize(rawPalmForward), lDir)
      : 1.0
    if palmForwardDot < 0.25 {
      // Re-aim rawHandDelta's longitudinal axis smoothly toward lDir without flipping roll.
      let curHandLong = rawHandDelta.act(SIMD3<Float>(s, 0, 0))
      let fixSwing = quatFromTo(curHandLong, lDir)
      let tFix = min(1, max(0, (0.25 - palmForwardDot) / 0.55))
      effectiveTargetHandDelta = simd_normalize(simd_slerp(ident, fixSwing, tFix) * rawHandDelta)
    }

    let relWorld = simd_normalize(effectiveTargetHandDelta * loDelta.inverse)
    let proj = lDir * simd_dot(relWorld.imag, lDir)
    var twist = simd_quatf(ix: proj.x, iy: proj.y, iz: proj.z, r: relWorld.real)
    if simd_length_squared(twist.vector) > 1e-6 {
      twist = simd_normalize(twist)
      if twist.real < 0 { twist = -twist }
    } else {
      twist = ident
    }
    var swing = simd_normalize(relWorld * twist.inverse)
    if swing.real < 0 { swing = -swing }

    // When the arm hangs down at rest beside the hips (lDir.y < -0.65), relax wrist cocking so
    // resting hands hang straight and naturally instead of bending outward like flippers.
    let restRelax = min(1, max(0, (-lDir.y - 0.65) / 0.25))
    let maxWristSwing: Float = 0.90 * (1 - 0.60 * restRelax)  // ~52° active signing, ~21° hanging rest
    let swingAngle = 2 * acos(min(1, max(-1, swing.real)))
    if swingAngle > maxWristSwing, simd_length_squared(swing.imag) > 1e-8 {
      swing = simd_quatf(angle: maxWristSwing, axis: simd_normalize(swing.imag))
    }
    let maxTwist: Float = 1.65  // ~95° physiological forearm pronation/supination
    let twistAngle = 2 * acos(min(1, max(-1, twist.real)))
    if twistAngle > maxTwist, simd_length_squared(twist.imag) > 1e-8 {
      twist = simd_quatf(angle: maxTwist, axis: simd_normalize(twist.imag))
    }

    if let lower, hasLower {
      let halfTwist = simd_slerp(ident, twist, 0.5)
      lower.entity.setOrientation(simd_normalize(halfTwist * loBaseStage), relativeTo: stageAnchor)
    }
    var finalHandDelta = simd_normalize(swing * twist * loDelta)

    // Torso-tangent finger deflection: when the wrist is in front of the torso/head, prevent
    // noisy 2D hand orientations from aiming the fingers backward (-Z) into the chest/belly,
    // and gently roll inward-facing palms slightly upward/sideways so curled fingertips stay clear.
    let actualWristPos = palm.hand.position(relativeTo: stageAnchor)
    let nearBodyFront =
      abs(actualWristPos.x) < 0.80 && actualWristPos.y > -1.05 && actualWristPos.y < 0.78
      && actualWristPos.z < 0.96
    if nearBodyFront {
      let handLong = finalHandDelta.act(SIMD3<Float>(s, 0, 0))
      let minAllowedZ: Float = 0.04
      if handLong.z < minAllowedZ {
        var safeDir = SIMD3<Float>(handLong.x, handLong.y, minAllowedZ)
        if simd_length_squared(safeDir) < 1e-4 {
          safeDir = SIMD3<Float>(-s * 0.4, 0.9, 0.20)
        }
        let deflect = quatFromTo(handLong, simd_normalize(safeDir))
        finalHandDelta = simd_normalize(deflect * finalHandDelta)
      }
      // If palm still faces straight back into the chest (palmInward.z < -0.45), roll smoothly
      // around the hand's longitudinal axis toward +Y (palm slightly up/sideways) so curled tips stay clear.
      let palmInward = finalHandDelta.act(SIMD3<Float>(0, -1, 0))
      if palmInward.z < -0.45 {
        let longAxis = simd_normalize(finalHandDelta.act(SIMD3<Float>(s, 0, 0)))
        let upHint = SIMD3<Float>(0, 1, 0.35)
        let targetPalm = upHint - longAxis * simd_dot(upHint, longAxis)
        let curPalm = palmInward - longAxis * simd_dot(palmInward, longAxis)
        if simd_length_squared(targetPalm) > 1e-4 && simd_length_squared(curPalm) > 1e-4 {
          let tN = simd_normalize(targetPalm)
          let cN = simd_normalize(curPalm)
          let rollAngle = atan2(simd_dot(longAxis, simd_cross(cN, tN)), min(1, max(-1, simd_dot(cN, tN))))
          let strength = min(1, max(0, (-0.45 - palmInward.z) / 0.55)) * 0.65
          finalHandDelta = simd_normalize(simd_quatf(angle: rollAngle * strength, axis: longAxis) * finalHandDelta)
        }
      }
    }

    palm.hand.setOrientation(simd_normalize(finalHandDelta * palm.restHandRot), relativeTo: stageAnchor)
    return rawHandDelta
  }

  private func aim(_ rest: BoneRest, toward direction: SIMD3<Float>) {
    guard simd_length_squared(direction) > 1e-6 else { return }
    let targetDir = simd_normalize(direction)
    let delta = quatFromTo(rest.restStageDir, targetDir)
    rest.entity.setOrientation(simd_normalize(delta * rest.restStageRot), relativeTo: stageAnchor)
  }

  private func applyExpressions(
    on entity: VRMEntity, frame: PoseFrame, face: FaceExpressionSwift, available: Set<ExpressionKey>
  ) {
    var weights = [ExpressionKey: CGFloat]()
    let rawArkit = MotionRefiner.arkitWeights(from: frame)

    let autoBlink = StudioMicroMotion.naturalBlinkWeight(at: elapsed)

    for name in arkitBlendshapeNames {
      let key = ExpressionKey.custom(name)
      guard available.contains(key) else { continue }
      if let weight = rawArkit[name] {
        weights[key] = CGFloat(name == "tongueOut" && installedManifest?.supportsTongueOut != true ? 0 : weight)
      }
    }

    // Apply geometric NMM expressions (especially for neural-slg / Vision frames without ARKit).
    let syntheticBlink = rawArkit["eyeBlinkLeft"] == nil && rawArkit["eyeBlinkRight"] == nil ? autoBlink : 0
    let geoEyeBlinkL = rawArkit["eyeBlinkLeft"] ?? max(syntheticBlink, min(1, max(0, 1 - face.eye.x)))
    let geoEyeBlinkR = rawArkit["eyeBlinkRight"] ?? max(syntheticBlink, min(1, max(0, 1 - face.eye.y)))
    let geoJawOpen = rawArkit["jawOpen"] ?? min(1, max(0, face.mouthOpen))
    let geoPucker = rawArkit["mouthPucker"] ?? min(1, max(0, 1 - face.mouthWidth) * 1.4)
    let geoSmile = max(
      VRMAvatarStageView.averageSmile(left: rawArkit["mouthSmileLeft"], right: rawArkit["mouthSmileRight"]),
      min(1, max(0, (face.mouthWidth - 1) * 1.8)))
    let geoBrowUp = max(
      rawArkit["browInnerUp"] ?? 0, min(1, max(0, (face.brow.x + face.brow.y) * 0.5)))

    let customFallbacks: [(String, Float)] = [
      ("eyeBlinkLeft", geoEyeBlinkL), ("eyeBlinkRight", geoEyeBlinkR), ("jawOpen", geoJawOpen),
      ("mouthPucker", geoPucker), ("mouthSmileLeft", geoSmile), ("mouthSmileRight", geoSmile),
      ("browInnerUp", geoBrowUp),
    ]
    for (name, value) in customFallbacks {
      let key = ExpressionKey.custom(name)
      if available.contains(key), weights[key] == nil { weights[key] = CGFloat(min(1, max(0, value))) }
    }
    let presets: [(ExpressionPreset, [String], Float)] = [
      (.blinkLeft, ["eyeBlinkLeft"], geoEyeBlinkL), (.blinkRight, ["eyeBlinkRight"], geoEyeBlinkR),
      (.aa, ["jawOpen"], geoJawOpen * 0.75), (.ou, ["mouthPucker"], geoPucker * 0.7),
      (.happy, ["mouthSmileLeft", "mouthSmileRight"], geoSmile * 0.8),
      (.surprised, ["browInnerUp"], geoBrowUp * 0.7),
    ]
    for (preset, names, value) in presets {
      let key = ExpressionKey.preset(preset)
      if available.contains(key), !names.contains(where: { available.contains(.custom($0)) }) {
        weights[key] = CGFloat(min(1, max(0, value)))
      }
    }

    applyOwnedWeights(weights, to: entity)
  }

  private func palmBasis(
    wrist: SIMD3<Float>, index: SIMD3<Float>, middle: SIMD3<Float>, pinky: SIMD3<Float>
  ) -> simd_quatf? {
    let yVec = middle - wrist
    guard simd_length_squared(yVec) > 1e-6 else { return nil }
    let y = simd_normalize(yVec)
    let crossZ = simd_cross(index - pinky, y)
    guard simd_length_squared(crossZ) > 1e-6 else { return nil }
    let z = simd_normalize(crossZ)
    let x = simd_normalize(simd_cross(y, z))
    return simd_normalize(simd_quatf(simd_float3x3(columns: (x, y, z))))
  }

  private func quatFromTo(_ from: SIMD3<Float>, _ to: SIMD3<Float>) -> simd_quatf {
    let u = simd_normalize(from)
    let v = simd_normalize(to)
    let dot = simd_dot(u, v)
    if dot > 0.9999 {
      return simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
    }
    if dot < -0.9995 {
      let seed = abs(u.x) < 0.9 ? SIMD3<Float>(1, 0, 0) : SIMD3<Float>(0, 1, 0)
      let axis = simd_normalize(simd_cross(seed, u))
      return simd_quatf(angle: .pi, axis: axis)
    }
    return simd_normalize(simd_quatf(from: u, to: v))
  }
}
