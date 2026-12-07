import SceneKit
import SwiftUI

public struct AvatarStageView: UIViewRepresentable {
  let clip: CanonicalClip?, speed: PlaybackSpeed, isLightSurface: Bool
  let rendererReady: Bool
  let unavailableMotionGeneration: UUID?
  let onMotionUnavailable: @MainActor (UUID, PlaybackFinishReason) -> Void
  @Binding var isPlaying: Bool
  @Binding var progress: Double

  public init(
    clip: CanonicalClip?, isPlaying: Binding<Bool>, speed: PlaybackSpeed, progress: Binding<Double>,
    isLightSurface: Bool = false,
    rendererReady: Bool = true,
    unavailableMotionGeneration: UUID? = nil,
    onMotionUnavailable: @escaping @MainActor (UUID, PlaybackFinishReason) -> Void = { _, _ in }
  ) {
    self.clip = clip
    self._isPlaying = isPlaying
    self.speed = speed
    self._progress = progress
    self.isLightSurface = isLightSurface
    self.rendererReady = rendererReady
    self.unavailableMotionGeneration = unavailableMotionGeneration
    self.onMotionUnavailable = onMotionUnavailable
  }
  public func makeCoordinator() -> Coordinator { Coordinator(self) }
  public func makeUIView(context: Context) -> SCNView {
    let v = SCNView()
    context.coordinator.install(v)
    return v
  }
  public func updateUIView(_ view: SCNView, context: Context) {
    context.coordinator.update(self, view)
  }
  public static func dismantleUIView(_ view: SCNView, coordinator: Coordinator) {
    coordinator.link?.invalidate()
  }

  @MainActor public final class Coordinator: NSObject {
    var owner: AvatarStageView
    var link: CADisplayLink?
    private let scene = SCNScene(), head = SCNNode()
    private var torso = SCNNode(), chest = SCNNode(), clavicle = SCNNode(), neck = SCNNode(), trim = SCNNode()
    private var eyes = [SCNNode](), brows = [SCNNode](), mouth = SCNNode()
    private var arms = [Arm]()
    private var previous: CFTimeInterval?
    private var ready = false
    private var reportedUnavailable: UUID?
    private var lastRender: Double = -1
    private var renderedID: String?
    private let shirt = UIColor(red: 0.12, green: 0.31, blue: 0.33, alpha: 1)
    private let skin = UIColor(red: 0.88, green: 0.63, blue: 0.46, alpha: 1)
    private let ink = UIColor(red: 0.16, green: 0.12, blue: 0.13, alpha: 1)
    init(_ owner: AvatarStageView) { self.owner = owner }

    private struct Arm {
      let shoulder, upper, lower, elbow, wrist, hand, palm: SCNNode
      let joints, bones: [SCNNode]
    }
    private func material(_ color: UIColor) -> SCNMaterial {
      let m = SCNMaterial()
      m.diffuse.contents = color
      m.lightingModel = .physicallyBased
      m.roughness.contents = 0.72
      return m
    }
    private func node(_ geometry: SCNGeometry, _ color: UIColor, parent: SCNNode? = nil) -> SCNNode
    {
      geometry.firstMaterial = material(color)
      let n = SCNNode(geometry: geometry)
      (parent ?? scene.rootNode).addChildNode(n)
      return n
    }
    private func oval(
      _ color: UIColor, _ scale: PosePoint, _ position: PosePoint = .zero, parent: SCNNode? = nil
    ) -> SCNNode {
      let n = node(SCNSphere(radius: 1), color, parent: parent)
      n.simdScale = scale
      n.simdPosition = position
      return n
    }
    private func rod(_ color: UIColor, parent: SCNNode? = nil) -> SCNNode {
      let g = SCNCylinder(radius: 1, height: 1)
      g.radialSegmentCount = 16
      return node(g, color, parent: parent)
    }
    private func segment(_ node: SCNNode, _ a: PosePoint, _ b: PosePoint, _ r: Float) {
      let d = b - a
      let length = simd_length(d)
      node.simdPosition = (a + b) * 0.5
      node.simdScale = .init(r, length, r)
      if length > 0.0001 { node.simdOrientation = .init(from: PosePoint(0, 1, 0), to: d / length) }
    }
    func install(_ v: SCNView) {
      v.scene = scene
      v.backgroundColor = .clear
      v.isOpaque = false
      scene.background.contents = UIColor.clear
      v.antialiasingMode = .multisampling4X
      v.allowsCameraControl = true
      let camera = SCNNode()
      camera.camera = SCNCamera()
      camera.camera?.fieldOfView = 38
      camera.position = .init(0, -0.12, 3.65)
      scene.rootNode.addChildNode(camera)
      v.pointOfView = camera
      v.defaultCameraController.target = .init(0, -0.10, 0)
      for (p, c, power) in [
        (SCNVector3(-2, 3, 3), UIColor(red: 1, green: 0.90, blue: 0.79, alpha: 1), 1050),
        (.init(2, 1, 2), UIColor(red: 0.77, green: 0.90, blue: 1, alpha: 1), 620),
        (.init(1, 2, -2), UIColor(red: 0.67, green: 1, blue: 0.91, alpha: 1), 760),
      ] {
        let n = SCNNode()
        n.light = SCNLight()
        n.light?.type = .directional
        n.light?.color = c
        n.light?.intensity = CGFloat(power)
        n.position = p
        n.look(at: SCNVector3Zero)
        scene.rootNode.addChildNode(n)
      }
      torso = oval(shirt, .init(0.40, 0.56, 0.15))
      chest = oval(shirt, .init(0.49, 0.20, 0.145))
      clavicle = rod(shirt)
      let collar = SCNTorus(ringRadius: 0.12, pipeRadius: 0.022)
      trim = node(collar, UIColor(red: 0.24, green: 0.49, blue: 0.50, alpha: 1))
      neck = rod(skin)
      scene.rootNode.addChildNode(head)
      _ = oval(skin, .init(0.224, 0.282, 0.207), parent: head)
      _ = oval(ink, .init(0.229, 0.14, 0.204), .init(0, 0.18, -0.024), parent: head)
      _ = oval(skin, .init(0.036, 0.048, 0.037), .init(0, -0.005, 0.2), parent: head)
      for side: Float in [1, -1] {
        _ = oval(skin, .init(0.045, 0.068, 0.038), .init(side * 0.214, -0.01, 0), parent: head)
        eyes.append(
          oval(ink, .init(0.024, 0.023, 0.015), .init(side * 0.082, 0.037, 0.19), parent: head))
        brows.append(
          oval(ink, .init(0.054, 0.012, 0.014), .init(side * 0.084, 0.094, 0.186), parent: head))
        let h = SCNNode()
        let p = SCNNode()
        scene.rootNode.addChildNode(h)
        h.addChildNode(p)
        arms.append(
          Arm(
            shoulder: oval(shirt, .init(repeating: 0.094)),
            upper: rod(shirt), lower: rod(shirt), elbow: oval(shirt, .init(repeating: 0.082)),
            wrist: oval(skin, .init(repeating: 0.046)),
            hand: h, palm: p,
            joints: (0..<21).map { _ in oval(skin, .init(repeating: 0.017), parent: h) },
            bones: (0..<20).map { _ in rod(skin, parent: h) }))
      }
      mouth = oval(
        .init(red: 0.47, green: 0.22, blue: 0.19, alpha: 1), .init(0.063, 0.011, 0.015),
        .init(0, -0.101, 0.19), parent: head)
      let l = CADisplayLink(target: self, selector: #selector(tick(_:)))
      l.preferredFramesPerSecond = 60
      l.add(to: .main, forMode: .common)
      link = l
      ready = true
      update(owner, v)
    }
    func update(_ new: AvatarStageView, _ view: SCNView) {
      owner = new
      if new.rendererReady, let generation = new.unavailableMotionGeneration, reportedUnavailable != generation {
        reportedUnavailable = generation
        Task { @MainActor in new.onMotionUnavailable(generation, .vrmFailure) }
      }
      link?.isPaused = !ready || !new.rendererReady || !new.isPlaying || new.clip == nil || new.unavailableMotionGeneration != nil
      if link?.isPaused == true { previous = nil }
      draw()
    }
    @objc private func tick(_ link: CADisplayLink) {
      guard ready, owner.rendererReady, owner.unavailableMotionGeneration == nil,
            owner.isPlaying, let clip = owner.clip, clip.durationSeconds > 0 else { return }
      let dt = max(0, link.timestamp - (previous ?? link.timestamp))
      previous = link.timestamp
      owner.progress = min(1, owner.progress + dt * owner.speed.rawValue / clip.durationSeconds)
      draw()
      if owner.progress >= 1 {
        owner.isPlaying = false
        previous = nil
        link.isPaused = true
      }
    }
    private func draw() {
      let clip = owner.clip ?? StarterClips.hello
      let progress = owner.clip == nil ? 0 : owner.progress
      if lastRender == progress && renderedID == clip.id { return }
      lastRender = progress
      renderedID = clip.id
      guard
        let frame = CanonicalPoseMath.interpolatePose(
          clip: clip, timeMs: progress * clip.durationSeconds * 1000),
        let rawPose = CanonicalPoseMath.rigPose(frame: frame, clip: clip)
      else { return }
      let p = MotionRefiner.enforceBiomechanics(rawPose)
      let b = p.body
      let shoulder = (b[6] + b[7]) * 0.5
      let shoulderVec = b[6] - b[7]
      let shoulderYaw = atan2(-shoulderVec.z, max(0.05, shoulderVec.x))
      let torsoOrient = simd_quatf(angle: shoulderYaw, axis: PosePoint(0, 1, 0))
      let backOffset = torsoOrient.act(PosePoint(0, 0, -0.075))
      segment(clavicle, b[6], b[7], 0.094)
      chest.simdScale = PosePoint(max(0.46, simd_length(shoulderVec) * 0.48), 0.20, 0.145)
      chest.simdPosition = shoulder + PosePoint(0, -0.09, 0) + torsoOrient.act(PosePoint(0, 0, -0.05))
      chest.simdOrientation = torsoOrient
      torso.simdPosition = shoulder * 0.45 + b[12] * 0.55 + PosePoint(0, -0.02, 0) + backOffset
      torso.simdOrientation = torsoOrient
      let neckBase = shoulder + torsoOrient.act(PosePoint(0, 0.055, -0.05))
      trim.simdPosition = neckBase
      trim.simdOrientation = torsoOrient
      let eyeMid = (b[2] + b[3]) * 0.5
      let clampedHeadZ = min(max(eyeMid.z - 0.15, shoulder.z - 0.10), shoulder.z + 0.16)
      let headY = shoulder.y + 0.42 + (eyeMid.y - shoulder.y - 0.52) * 0.45
      head.simdPosition = PosePoint(eyeMid.x, headY, clampedHeadZ)
      head.simdOrientation = p.head
      segment(neck, neckBase - PosePoint(0, 0.06, 0), head.simdPosition - PosePoint(0, 0.14, 0), 0.088)
      mouth.scale.x = 0.063 * p.face.mouthWidth
      mouth.scale.y = 0.011 + 0.041 * p.face.mouthOpen
      mouth.eulerAngles.z = 0.25 * p.face.mouthTilt
      for i in 0..<2 {
        eyes[i].scale.y = 0.023 * p.face.eye[i]
        brows[i].position.y = 0.094 + 0.04 * p.face.brow[i]
        let a = arms[i]
        a.shoulder.simdPosition = b[6 + i]
        segment(a.upper, b[6 + i], b[8 + i], 0.092)
        segment(a.lower, b[8 + i], b[10 + i], 0.066)
        a.elbow.simdPosition = b[8 + i]
        a.wrist.simdPosition = b[10 + i]
        guard let points = i == 0 ? p.left : p.right else {
          a.hand.isHidden = true
          continue
        }
        a.hand.isHidden = false
        let vertices = [0, 1, 5, 9, 13, 17].map { SCNVector3(points[$0]) }
        let triangles: [Int32] = [0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 5]
        let across = points[5] - points[17]
        let along = points[9] - points[0]
        let cross = simd_cross(across, along)
        let normal = simd_length(cross) > 0.00001 ? simd_normalize(cross) : PosePoint(0, 0, 1)
        let normals = Array(repeating: SCNVector3(normal), count: vertices.count)
        let geo = SCNGeometry(
          sources: [.init(vertices: vertices), .init(normals: normals)],
          elements: [.init(indices: triangles, primitiveType: .triangles)])
        geo.firstMaterial = a.palm.geometry?.firstMaterial ?? material(skin)
        geo.firstMaterial?.isDoubleSided = true
        a.palm.geometry = geo
        for j in 0..<21 {
          a.joints[j].simdPosition = points[j]
          if j > 0 {
            segment(
              a.bones[j - 1], points[j % 4 == 1 ? 0 : j - 1], points[j], j % 4 == 1 ? 0.025 : 0.017)
          }
        }
      }
    }
  }
}
