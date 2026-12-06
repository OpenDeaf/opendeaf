import Combine
import RealityKit
import SwiftUI
import VRMKit
import VRMRealityKit
import simd

/// Photorealistic / VRM 1.0 human signer rendered natively with RealityKit and VRMKit.
/// Supports BOTH legacy `opendeaf.pose.v1` (`CanonicalClip`) and direct 55-bone bind-frame
/// `opendeaf.motion.v3` (`MotionWireV3.Chunk`) playback with 50/50 forearm twist split,
/// dynamic thumb rest calibration, helper-node cancellation (`LeftFingerBase`/`RightFingerBase`),
/// missing-jaw fallback, and single eye-gaze/blink ownership.
@available(iOS 18.0, *)
public struct VRMAvatarStageView: View {
  let clip: CanonicalClip?
  let motionChunk: MotionWireV3.Chunk?
  let speed: PlaybackSpeed
  let isLightSurface: Bool
  let customVrmURL: URL?
  let cameraYawDegrees: Float
  let loopMotionV3: Bool
  @Binding var isPlaying: Bool
  @Binding var progress: Double

  @StateObject private var controller = VRMStageController()
  @Environment(\.odTheme) private var theme

  public init(
    clip: CanonicalClip?,
    motionChunk: MotionWireV3.Chunk? = nil,
    isPlaying: Binding<Bool>,
    speed: PlaybackSpeed,
    progress: Binding<Double>,
    isLightSurface: Bool = false,
    customVrmURL: URL? = nil,
    cameraYawDegrees: Float = 0,
    loopMotionV3: Bool = true
  ) {
    self.clip = clip
    self.motionChunk = motionChunk
    self._isPlaying = isPlaying
    self.speed = speed
    self._progress = progress
    self.isLightSurface = isLightSurface
    self.customVrmURL = customVrmURL
    self.cameraYawDegrees = cameraYawDegrees
    self.loopMotionV3 = loopMotionV3
  }

  public var body: some View {
    ZStack {
      if controller.loadFailed {
        AvatarStageView(
          clip: clip, isPlaying: $isPlaying, speed: speed, progress: $progress,
          isLightSurface: isLightSurface)
      } else {
        RealityView { content in
          controller.installScene(into: &content)
        } update: { _ in
          controller.syncInput(
            clip: clip,
            motionChunk: motionChunk,
            speed: speed,
            cameraYawDegrees: cameraYawDegrees,
            loopMotionV3: loopMotionV3,
            isPlaying: $isPlaying,
            progress: $progress)
        }
        .task(id: customVrmURL?.path ?? "bundled-default") {
          await controller.loadAvatar(customURL: customVrmURL)
        }
      }

      if controller.isLoading && !controller.loadFailed {
        VStack(spacing: 10) {
          ProgressView()
            .tint(theme.neural)
          Text("Loading digital signer…")
            .font(OpenDeafType.monoSmall)
            .foregroundStyle(theme.textSecondary)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
        .background(.ultraThinMaterial, in: Capsule())
      }
    }
    .onChange(of: clip?.id) { _, _ in
      controller.syncInput(
        clip: clip, motionChunk: motionChunk, speed: speed,
        cameraYawDegrees: cameraYawDegrees, loopMotionV3: loopMotionV3,
        isPlaying: $isPlaying, progress: $progress)
    }
    .onChange(of: motionChunk?.streamID) { _, _ in
      controller.syncInput(
        clip: clip, motionChunk: motionChunk, speed: speed,
        cameraYawDegrees: cameraYawDegrees, loopMotionV3: loopMotionV3,
        isPlaying: $isPlaying, progress: $progress)
    }
    .onChange(of: cameraYawDegrees) { _, _ in
      controller.syncInput(
        clip: clip, motionChunk: motionChunk, speed: speed,
        cameraYawDegrees: cameraYawDegrees, loopMotionV3: loopMotionV3,
        isPlaying: $isPlaying, progress: $progress)
    }
    .onChange(of: isPlaying) { _, _ in
      controller.syncInput(
        clip: clip, motionChunk: motionChunk, speed: speed,
        cameraYawDegrees: cameraYawDegrees, loopMotionV3: loopMotionV3,
        isPlaying: $isPlaying, progress: $progress)
    }
    .onChange(of: progress) { _, _ in
      controller.syncInput(
        clip: clip, motionChunk: motionChunk, speed: speed,
        cameraYawDegrees: cameraYawDegrees, loopMotionV3: loopMotionV3,
        isPlaying: $isPlaying, progress: $progress)
    }
  }
}

@available(iOS 18.0, *)
@MainActor
private final class VRMStageController: ObservableObject {
  @Published var isLoading = true
  @Published var loadFailed = false

  private let stageAnchor = Entity()
  private let avatarRoot = Entity()
  private var cameraEntity: PerspectiveCamera?
  private var vrmEntity: VRMEntity?
  private var updateSub: EventSubscription?
  private var rig: CapturedRig?
  private var v3Rig: CapturedV3Rig?

  private var clip: CanonicalClip?
  private var motionChunk: MotionWireV3.Chunk?
  private var speed: PlaybackSpeed = .normal
  private var cameraYawDegrees: Float = 0
  private var appliedCameraYawDegrees: Float = .nan
  private var loopMotionV3 = true
  private var isPlayingBinding: Binding<Bool>?
  private var progressBinding: Binding<Double>?

  private var elapsed: TimeInterval = 0
  private var activeDriver: DriverMode = .v1
  private var v3LocalProgress: Double = 0
  private var v3LastSyncedProgress: Double = -1
  private var v3LastProgressSyncTime: TimeInterval = 0
  private var v3StreamID: UUID?
  private var v3RootRef: SIMD3<Float>?
  private var lastRenderedProgress: Double = -1
  private var lastRenderedClipID: String?
  private var loadedKey: String?
  private let cameraRadius: Float = 4.45
  private let cameraTarget = SIMD3<Float>(0, -0.05, 0)
  private var activeCameraPosition = SIMD3<Float>(0, -0.05, 4.45)

  private enum DriverMode { case v1, v3 }

  private static let vrm55HumanoidBone: [HumanoidBone] = [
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
    let hasJawBone: Bool
    let hipsNode: Entity?
    let hipsRestPos: SIMD3<Float>
    let hipsParentStageInv: simd_quatf
    let hipsRootScale: Float
  }

  init() {
    stageAnchor.addChild(avatarRoot)
  }

  func installScene(into content: inout RealityViewCameraContent) {
    #if os(iOS)
      content.camera = .virtual
    #endif
    guard stageAnchor.scene == nil else { return }

    let camera = PerspectiveCamera()
    camera.camera.fieldOfViewInDegrees = 36
    cameraEntity = camera
    stageAnchor.addChild(camera)
    updateCameraTransform(force: true)

    // Balanced portrait 3-point lighting with controlled specular so skin and dark polo shirt read naturally.
    let lights: [(SIMD3<Float>, UIColor, Float)] = [
      (SIMD3(-1.9, 2.5, 3.2), UIColor(red: 1.0, green: 0.95, blue: 0.89, alpha: 1), 1250),
      (SIMD3(2.2, 1.0, 2.7), UIColor(red: 0.86, green: 0.93, blue: 1.0, alpha: 1), 780),
      (SIMD3(0.7, 2.2, -2.5), UIColor(red: 0.56, green: 0.96, blue: 0.88, alpha: 1), 920),
      (SIMD3(0.0, 0.15, 3.2), UIColor(red: 1.0, green: 0.97, blue: 0.95, alpha: 1), 380),
    ]
    for (pos, color, intensity) in lights {
      let light = DirectionalLight()
      light.light.color = color
      light.light.intensity = intensity
      light.look(at: cameraTarget, from: pos, relativeTo: nil)
      stageAnchor.addChild(light)
    }

    if avatarRoot.parent !== stageAnchor {
      stageAnchor.addChild(avatarRoot)
    }
    content.add(stageAnchor)

    updateSub = content.subscribe(to: SceneEvents.Update.self) { [weak self] event in
      MainActor.assumeIsolated {
        self?.stepFrame(dt: event.deltaTime)
      }
    }
  }

  private func updateCameraTransform(force: Bool = false) {
    guard let cameraEntity else { return }
    guard force || abs(appliedCameraYawDegrees - cameraYawDegrees) > 1e-3 else { return }
    appliedCameraYawDegrees = cameraYawDegrees
    let rad = cameraYawDegrees * .pi / 180
    let pos = SIMD3<Float>(
      sin(rad) * cameraRadius,
      cameraTarget.y,
      cos(rad) * cameraRadius
    )
    activeCameraPosition = pos
    cameraEntity.look(at: cameraTarget, from: pos, relativeTo: nil)
  }

  func syncInput(
    clip: CanonicalClip?,
    motionChunk: MotionWireV3.Chunk?,
    speed: PlaybackSpeed,
    cameraYawDegrees: Float,
    loopMotionV3: Bool,
    isPlaying: Binding<Bool>,
    progress: Binding<Double>
  ) {
    self.clip = clip
    self.speed = speed
    self.cameraYawDegrees = cameraYawDegrees
    self.loopMotionV3 = loopMotionV3
    self.isPlayingBinding = isPlaying
    self.progressBinding = progress
    updateCameraTransform()

    if motionChunk?.streamID != v3StreamID || motionChunk?.frames.count != self.motionChunk?.frames.count {
      self.motionChunk = motionChunk
      self.v3StreamID = motionChunk?.streamID
      self.v3RootRef = nil
      self.v3LocalProgress = progress.wrappedValue
      self.v3LastSyncedProgress = progress.wrappedValue
    } else {
      self.motionChunk = motionChunk
      // Detect external timeline scrubbing vs our own throttled progress write-back.
      let boundProgress = progress.wrappedValue
      if abs(boundProgress - v3LastSyncedProgress) > 0.025 {
        v3LocalProgress = min(1, max(0, boundProgress))
        v3LastSyncedProgress = v3LocalProgress
      }
    }
  }

  func loadAvatar(customURL: URL?) async {
    let resolvedURL =
      customURL ?? Bundle.main.url(forResource: "OpenDeafHuman", withExtension: "vrm")
    let targetKey = resolvedURL?.path ?? "missing"
    if loadedKey == targetKey && vrmEntity != nil {
      isLoading = false
      return
    }
    loadedKey = targetKey
    isLoading = true
    loadFailed = false

    guard let url = resolvedURL else {
      isLoading = false
      loadFailed = true
      return
    }

    do {
      let loader = try VRMEntityLoader(withURL: url, maxTextureDimension: 1024)
      let entity = try await loader.loadEntity()
      guard loadedKey == targetKey else { return }

      vrmEntity?.removeFromParent()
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

      entity.isAutomaticUpdateEnabled = false
      entity.setMToonLighting(
        direction: simd_normalize(SIMD3<Float>(-1.8, 2.5, 3.2)),
        color: SIMD3<Float>(1.0, 0.95, 0.88),
        ambient: SIMD3<Float>(0.34, 0.36, 0.38))
      entity.lookAtTarget = .position(activeCameraPosition)
      entity.resetSpringBones()

      vrmEntity = entity
      // Capture both v3 bind-frame rig and legacy v1 rig cleanly in untouched bind T-pose.
      v3Rig = captureV3Rig(from: entity)
      rig = captureRig(from: entity)
      v3RootRef = nil
      lastRenderedClipID = nil
      lastRenderedProgress = -1
      isLoading = false
      applyCurrentPose(dt: 0)
    } catch {
      isLoading = false
      loadFailed = true
    }
  }

  /// Captures exact bind-frame `P_j = L_j * W_j^-1 * C_a^-1` and `S_j = C_j * W_j` constants
  /// across all present humanoid bones, cancelling unposed helper nodes (`LeftFingerBase`/`RightFingerBase`)
  /// and dynamically calibrating the avatar's thumb bind axis (`45°` on `OpenDeafHuman.vrm`) to canonical `36.87°`.
  private func captureV3Rig(from entity: VRMEntity) -> CapturedV3Rig {
    let h = entity.humanoid
    let ident = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)

    var present = [Int: Entity]()
    for i in 0..<55 {
      if let node = h.node(for: Self.vrm55HumanoidBone[i]) {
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
      hasJawBone: present[24] != nil,
      hipsNode: hipsNode,
      hipsRestPos: hipsRestPos,
      hipsParentStageInv: hipsParentStageInv,
      hipsRootScale: hipsRootScale)
  }

  private func resetV3BonesToBind() {
    guard let v3Rig else { return }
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

  private func stepFrame(dt: TimeInterval) {
    elapsed += max(0, dt)
    if let motionChunk, !motionChunk.frames.isEmpty {
      let duration = Double(motionChunk.frames.count) / Double(MotionWireV3.fps)
      if duration > 0, isPlayingBinding?.wrappedValue == true {
        let next = v3LocalProgress + dt * speed.rawValue / duration
        if next >= 1.0 {
          if loopMotionV3 {
            v3LocalProgress = next.truncatingRemainder(dividingBy: 1.0)
          } else {
            v3LocalProgress = 1.0
            isPlayingBinding?.wrappedValue = false
          }
        } else {
          v3LocalProgress = next
        }
        // Decouple 60 Hz RealityKit stepping from SwiftUI @Binding redraws (sync UI scrubber at ~20 Hz).
        if elapsed - v3LastProgressSyncTime >= 0.05 || !loopMotionV3 && v3LocalProgress >= 1.0 {
          v3LastProgressSyncTime = elapsed
          v3LastSyncedProgress = v3LocalProgress
          progressBinding?.wrappedValue = v3LocalProgress
        }
      }
      applyMotionV3Pose(chunk: motionChunk, progress: v3LocalProgress, dt: dt)
      return
    }

    if let clip, clip.durationSeconds > 0, isPlayingBinding?.wrappedValue == true {
      let current = progressBinding?.wrappedValue ?? 0
      let next = min(1, current + dt * speed.rawValue / clip.durationSeconds)
      progressBinding?.wrappedValue = next
      if next >= 1 {
        isPlayingBinding?.wrappedValue = false
      }
    }
    applyCurrentPose(dt: dt)
  }

  private func applyMotionV3Pose(chunk: MotionWireV3.Chunk, progress: Double, dt: TimeInterval) {
    guard let entity = vrmEntity, let v3Rig, let rig, !chunk.frames.isEmpty else { return }
    if activeDriver != .v3 {
      activeDriver = .v3
      resetV3BonesToBind()
    }

    let clamped = min(1.0, max(0.0, progress))
    let exactPos = clamped * Double(max(0, chunk.frames.count - 1))
    let i0 = Int(floor(exactPos))
    let i1 = min(i0 + 1, chunk.frames.count - 1)
    let frac = exactPos - Double(i0)
    let frame =
      frac > 1e-6
      ? MotionWireV3.interpolateFrame(chunk.frames[i0], chunk.frames[i1], t: frac)
      : chunk.frames[i0]

    let ident = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
    var D = [simd_quatf](repeating: ident, count: 55)
    for i in 0..<55 where (frame.boneMask & (UInt64(1) << i)) != 0 {
      if let mat = try? frame.rotations[i].matrix() {
        let fmat = simd_float3x3(
          SIMD3<Float>(mat.columns.0),
          SIMD3<Float>(mat.columns.1),
          SIMD3<Float>(mat.columns.2))
        D[i] = simd_normalize(simd_quatf(fmat))
      }
    }

    // 50/50 forearm pronation/supination twist distribution on (leftLowerArm=8, leftHand=9) & (12, 13).
    for (loIdx, handIdx) in [(8, 9), (12, 13)] {
      guard (frame.boneMask & (UInt64(1) << loIdx)) != 0,
            (frame.boneMask & (UInt64(1) << handIdx)) != 0
      else { continue }
      let split = MotionWireV3.splitForearmTwist(lower: D[loIdx], hand: D[handIdx], alpha: 0.5)
      D[loIdx] = split.lower
      D[handIdx] = split.hand
    }

    // Single eye-gaze ownership: disable automatic lookAtTarget when eye bone bits 22..23 are valid.
    let eyesObserved = ((frame.boneMask >> 22) & 0x3) != 0
    entity.lookAtTarget = eyesObserved ? nil : .position(activeCameraPosition)
    if eyesObserved {
      if (frame.boneMask & (UInt64(1) << 22)) != 0 { D[22] = MotionWireV3.clampEyeDelta(D[22]) }
      if (frame.boneMask & (UInt64(1) << 23)) != 0 { D[23] = MotionWireV3.clampEyeDelta(D[23]) }
    }

    // Hips root translation scaled by avatarShoulderWidth / 0.36 relative to first observed root.
    if let hips = v3Rig.hipsNode, (frame.boneMask & 1) != 0 {
      if v3RootRef == nil { v3RootRef = frame.root }
      if let ref = v3RootRef {
        let deltaWorld = (frame.root - ref) * v3Rig.hipsRootScale
        hips.position = v3Rig.hipsRestPos + v3Rig.hipsParentStageInv.act(deltaWorld)
      }
    }

    // Direct bind-frame retargeting: Q_local,j = normalize(P_j * D_j^eff * S_j).
    for b in v3Rig.bound {
      if !eyesObserved && (b.wireIndex == 22 || b.wireIndex == 23) {
        b.entity.transform.rotation = b.restLocal
        continue
      }
      var dEff = ident
      for m in b.missingAncestors { dEff = dEff * D[m] }
      dEff = dEff * D[b.wireIndex]
      b.entity.transform.rotation = simd_normalize(b.preQuat * dEff * b.postQuat)
    }

    applyExpressionsV3(
      on: entity,
      frame: frame,
      jawDelta: D[24],
      hasJawBone: v3Rig.hasJawBone,
      eyesObserved: eyesObserved,
      available: rig.availableExpressions)
    entity.invalidateSkinPose()
    entity.update(deltaTime: dt)
  }

  private func applyExpressionsV3(
    on entity: VRMEntity,
    frame: MotionWireV3.Frame,
    jawDelta: simd_quatf,
    hasJawBone: Bool,
    eyesObserved: Bool,
    available: Set<ExpressionKey>
  ) {
    var weights = [ExpressionKey: CGFloat]()
    let blinkCycle = elapsed.truncatingRemainder(dividingBy: 3.8)
    let autoBlink: Float = blinkCycle < 0.14 ? sin(Float(blinkCycle / 0.14) * .pi) : 0

    var arkit = [String: Float](minimumCapacity: arkitBlendshapeNames.count)
    for (i, name) in arkitBlendshapeNames.enumerated() {
      let obs = (frame.faceMask & (UInt64(1) << i)) != 0
      var w: Float = obs ? Float(min(1, max(0, frame.face[i]))) : 0
      // Single blink ownership: synthesize autoBlink ONLY when the eyeBlink channel is unobserved.
      if !obs && (i == 8 || i == 9) {
        w = autoBlink
      }
      arkit[name] = w
    }

    // Missing jaw bone fallback: project observed jaw delta (bit 24) into jawOpen/jawLeft/jawRight.
    let jawObserved = (frame.boneMask & (UInt64(1) << 24)) != 0
    if !hasJawBone && jawObserved {
      let fb = MotionWireV3.jawFallbackWeights(from: jawDelta)
      arkit["jawOpen"] = max(arkit["jawOpen"] ?? 0, fb.jawOpen)
      arkit["jawLeft"] = max(arkit["jawLeft"] ?? 0, fb.jawLeft)
      arkit["jawRight"] = max(arkit["jawRight"] ?? 0, fb.jawRight)
    }

    for (name, w) in arkit {
      let key = ExpressionKey.custom(name)
      if available.contains(key) {
        weights[key] = CGFloat(min(1, max(0, w)))
      }
    }

    // Suppress VRM gaze presets when eye bones own gaze so eye rotation is never double-applied.
    if eyesObserved {
      for preset: ExpressionPreset in [.lookUp, .lookDown, .lookLeft, .lookRight] {
        let key = ExpressionKey.preset(preset)
        if available.contains(key) { weights[key] = 0 }
      }
    }

    // Preset fallbacks only when the corresponding custom ARKit channel is absent on the VRM.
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
      if !drivenByCustom {
        weights[key] = CGFloat(min(1, max(0, val)))
      }
    }

    if !weights.isEmpty {
      entity.setExpressions(weights)
    }
  }

  private func applyCurrentPose(dt: TimeInterval) {
    guard let entity = vrmEntity, let rig else { return }
    if activeDriver != .v1 {
      activeDriver = .v1
      resetV3BonesToBind()
    }
    let activeClip = clip ?? StarterClips.hello
    let pVal = clip == nil ? 0 : (progressBinding?.wrappedValue ?? 0)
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

    let blinkCycle = elapsed.truncatingRemainder(dividingBy: 3.8)
    let autoBlink: Float = blinkCycle < 0.14 ? sin(Float(blinkCycle / 0.14) * .pi) : 0

    for name in arkitBlendshapeNames {
      let key = ExpressionKey.custom(name)
      guard available.contains(key) else { continue }
      var w = rawArkit[name] ?? 0
      if (name == "eyeBlinkLeft" || name == "eyeBlinkRight") && w < 0.15 {
        w = max(w, autoBlink)
      }
      weights[key] = CGFloat(w)
    }

    // Apply geometric NMM expressions (especially for neural-slg / Vision frames without ARKit).
    let geoEyeBlinkL = rawArkit["eyeBlinkLeft"] ?? max(autoBlink, min(1, max(0, 1 - face.eye.x)))
    let geoEyeBlinkR = rawArkit["eyeBlinkRight"] ?? max(autoBlink, min(1, max(0, 1 - face.eye.y)))
    let geoJawOpen = rawArkit["jawOpen"] ?? min(1, max(0, face.mouthOpen))
    let geoPucker = rawArkit["mouthPucker"] ?? min(1, max(0, 1 - face.mouthWidth) * 1.4)
    let geoSmile = max(
      (rawArkit["mouthSmileLeft"] ?? 0 + (rawArkit["mouthSmileRight"] ?? 0)) * 0.5,
      min(1, max(0, (face.mouthWidth - 1) * 1.8)))
    let geoBrowUp = max(
      rawArkit["browInnerUp"] ?? 0, min(1, max(0, (face.brow.x + face.brow.y) * 0.5)))

    let fallbackPairs: [(ExpressionKey, Float)] = [
      (.custom("eyeBlinkLeft"), geoEyeBlinkL),
      (.custom("eyeBlinkRight"), geoEyeBlinkR),
      (.custom("jawOpen"), geoJawOpen),
      (.custom("mouthPucker"), geoPucker),
      (.custom("mouthSmileLeft"), geoSmile),
      (.custom("mouthSmileRight"), geoSmile),
      (.custom("browInnerUp"), geoBrowUp),
      (.preset(.blinkLeft), geoEyeBlinkL),
      (.preset(.blinkRight), geoEyeBlinkR),
      (.preset(.aa), geoJawOpen * 0.75),
      (.preset(.ou), geoPucker * 0.7),
      (.preset(.happy), geoSmile * 0.8),
      (.preset(.surprised), geoBrowUp * 0.7),
    ]
    for (k, val) in fallbackPairs where available.contains(k) {
      if case .custom = k, !frame.hasArkitFace || weights[k] == nil {
        weights[k] = CGFloat(min(1, max(0, val)))
      } else if case .preset = k {
        weights[k] = CGFloat(min(1, max(0, val)))
      }
    }

    if !weights.isEmpty {
      entity.setExpressions(weights)
    }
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
