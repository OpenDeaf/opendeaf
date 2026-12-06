import Combine
import RealityKit
import SwiftUI
import VRMKit
import VRMRealityKit
import simd

/// Photorealistic / VRM 1.0 human signer rendered natively with RealityKit and VRMKit.
/// Drives humanoid bones, 52 ARKit blendshapes, eye gaze, living breathing, clavicle
/// follow-through, and SpringBones from canonical `opendeaf.pose.v1` clips.
@available(iOS 18.0, *)
public struct VRMAvatarStageView: View {
  let clip: CanonicalClip?
  let speed: PlaybackSpeed
  let isLightSurface: Bool
  let customVrmURL: URL?
  @Binding var isPlaying: Bool
  @Binding var progress: Double

  @StateObject private var controller = VRMStageController()
  @Environment(\.odTheme) private var theme

  public init(
    clip: CanonicalClip?,
    isPlaying: Binding<Bool>,
    speed: PlaybackSpeed,
    progress: Binding<Double>,
    isLightSurface: Bool = false,
    customVrmURL: URL? = nil
  ) {
    self.clip = clip
    self._isPlaying = isPlaying
    self.speed = speed
    self._progress = progress
    self.isLightSurface = isLightSurface
    self.customVrmURL = customVrmURL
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
            clip: clip, speed: speed, isPlaying: $isPlaying, progress: $progress)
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
      controller.syncInput(clip: clip, speed: speed, isPlaying: $isPlaying, progress: $progress)
    }
    .onChange(of: isPlaying) { _, _ in
      controller.syncInput(clip: clip, speed: speed, isPlaying: $isPlaying, progress: $progress)
    }
    .onChange(of: progress) { _, _ in
      controller.syncInput(clip: clip, speed: speed, isPlaying: $isPlaying, progress: $progress)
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
  private var vrmEntity: VRMEntity?
  private var updateSub: EventSubscription?
  private var rig: CapturedRig?

  private var clip: CanonicalClip?
  private var speed: PlaybackSpeed = .normal
  private var isPlayingBinding: Binding<Bool>?
  private var progressBinding: Binding<Double>?

  private var elapsed: TimeInterval = 0
  private var lastRenderedProgress: Double = -1
  private var lastRenderedClipID: String?
  private var loadedKey: String?
  private let cameraPosition = SIMD3<Float>(0, -0.05, 4.45)
  private let cameraTarget = SIMD3<Float>(0, -0.05, 0)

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
    let allPosedEntities: [Entity]
  }

  func installScene(into content: inout RealityViewCameraContent) {
    #if os(iOS)
      content.camera = .virtual
    #endif
    guard stageAnchor.scene == nil else { return }

    let camera = PerspectiveCamera()
    camera.camera.fieldOfViewInDegrees = 36
    camera.look(at: cameraTarget, from: cameraPosition, relativeTo: nil)
    stageAnchor.addChild(camera)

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

    stageAnchor.addChild(avatarRoot)
    content.add(stageAnchor)

    updateSub = content.subscribe(to: SceneEvents.Update.self) { [weak self] event in
      MainActor.assumeIsolated {
        self?.stepFrame(dt: event.deltaTime)
      }
    }
  }

  func syncInput(
    clip: CanonicalClip?,
    speed: PlaybackSpeed,
    isPlaying: Binding<Bool>,
    progress: Binding<Double>
  ) {
    self.clip = clip
    self.speed = speed
    self.isPlayingBinding = isPlaying
    self.progressBinding = progress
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
      entity.lookAtTarget = .position(cameraPosition)
      entity.resetSpringBones()

      vrmEntity = entity
      rig = captureRig(from: entity)
      lastRenderedClipID = nil
      lastRenderedProgress = -1
      isLoading = false
      applyCurrentPose(dt: 0)
    } catch {
      isLoading = false
      loadFailed = true
    }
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
      allPosedEntities: posed)
  }

  private func stepFrame(dt: TimeInterval) {
    elapsed += max(0, dt)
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

  private func applyCurrentPose(dt: TimeInterval) {
    guard let entity = vrmEntity, let rig else { return }
    let activeClip = clip ?? StarterClips.hello
    let pVal = clip == nil ? 0 : (progressBinding?.wrappedValue ?? 0)
    // Skip expensive bone retargeting when static pose hasn't changed, keeping breathing/blink light.
    let timeMs = pVal * activeClip.durationSeconds * 1000
    let needsRetarget =
      lastRenderedClipID != activeClip.id || abs(lastRenderedProgress - pVal) > 1e-5
      || (isPlayingBinding?.wrappedValue == true)
    _ = needsRetarget
    lastRenderedClipID = activeClip.id
    lastRenderedProgress = pVal

    guard
      let frame = CanonicalPoseMath.interpolatePose(clip: activeClip, timeMs: timeMs),
      let rawPose = CanonicalPoseMath.rigPose(frame: frame, clip: activeClip)
    else { return }
    let pose = MotionRefiner.enforceBiomechanics(rawPose)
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

    // 3. Shoulders, clavicles, arms, wrists, and articulated fingers (root -> tip).
    for i in 0..<2 {
      if let sh = rig.shoulders[i] {
        let lift = max(0, min(1, (b[8 + i].y - b[6 + i].y + 0.35) * 1.1))
        let shrugAngle = (i == 0 ? 1 : -1) * Float(0.09) * lift
        let shrugQuat = simd_quatf(angle: shrugAngle, axis: SIMD3(0, 0, 1))
        sh.entity.setOrientation(simd_normalize(shrugQuat * sh.restStageRot), relativeTo: stageAnchor)
      }
      if let upper = rig.upperArms[i] {
        let dir = b[8 + i] - b[6 + i]
        aim(upper, toward: dir)
      }
      if let lower = rig.lowerArms[i] {
        let dir = b[10 + i] - b[8 + i]
        aim(lower, toward: dir)
      }
      guard let palm = rig.palms[i] else { continue }
      let points = i == 0 ? pose.left : pose.right
      guard let points, points.count == 21 else {
        for (node, restRot) in palm.fingerReset {
          node.transform.rotation = restRot
        }
        continue
      }

      if let targetBasis = palmBasis(
        wrist: points[0], index: points[5], middle: points[9], pinky: points[17])
      {
        let rot = simd_normalize(targetBasis * palm.restPalmBasisInv * palm.restHandRot)
        palm.hand.setOrientation(rot, relativeTo: stageAnchor)
      }

      for fIdx in 0..<5 {
        for sIdx in 0..<3 {
          guard let bone = palm.fingers[fIdx][sIdx] else { continue }
          let baseIdx = 1 + fIdx * 4 + sIdx
          aim(bone, toward: points[baseIdx + 1] - points[baseIdx])
        }
      }
    }

    // 4. ARKit 52 + VRM expressions + natural spontaneous blink.
    applyExpressions(on: entity, frame: frame, face: pose.face, available: rig.availableExpressions)
    entity.lookAtTarget = .position(cameraPosition)
    entity.invalidateSkinPose(for: rig.allPosedEntities)
    entity.update(deltaTime: dt)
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
