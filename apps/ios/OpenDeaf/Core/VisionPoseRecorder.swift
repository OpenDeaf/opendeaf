@preconcurrency import AVFoundation
import SwiftUI
import Vision
import simd

public struct CameraPreviewView: UIViewRepresentable {
  public let session: AVCaptureSession?
  public init(session: AVCaptureSession?) { self.session = session }
  public final class Preview: UIView {
    public override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
    var preview: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
  }
  public func makeUIView(context: Context) -> Preview {
    let v = Preview()
    v.preview.videoGravity = .resizeAspectFill
    return v
  }
  public func updateUIView(_ v: Preview, context: Context) {
    if v.preview.session !== session { v.preview.session = session }
    if let c = v.preview.connection, c.isVideoRotationAngleSupported(90) {
      c.videoRotationAngle = 90
    }
  }
}

enum VisionPoseCaptureMath {
  static func shoulderBasis(left: PosePoint, right: PosePoint) -> simd_float3x3? {
    let axis = right - left
    let width = hypot(axis.x, axis.y)
    guard width.isFinite, width > 0.02 else { return nil }
    let x = PosePoint(axis.x / width, axis.y / width, 0)
    let y = PosePoint(-x.y, x.x, 0)
    return simd_float3x3(columns: (x, y, simd_cross(x, y)))
  }

  static func resample(_ a: PoseFrame, _ b: PoseFrame, at time: Double) -> PoseFrame {
    guard let start = a.timestampSeconds, let end = b.timestampSeconds, end > start else { return b }
    if abs(time - start) < 1e-8 { return a }
    if abs(time - end) < 1e-8 { return b }
    let fraction = Float((time - start) / (end - start))
    var frame = CanonicalPoseMath.blend(a, b, fraction: fraction)
    frame.timestampSeconds = time
    if end - start > 0.25 {
      frame.measurementSupport = .init()
      frame.hasLeftHand = false
      frame.hasRightHand = false
    }
    return frame
  }
}

private final class CaptureWorker: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate,
  @unchecked Sendable
{
  let session = AVCaptureSession()
  private let queue = DispatchQueue(label: "org.opendeaf.camera")
  private let body = VNDetectHumanBodyPoseRequest(), hands = VNDetectHumanHandPoseRequest()
  var deliver: (@Sendable (PoseFrame, LivePoseOverlay) -> Void)?
  private var previous: PoseFrame?
  func start(_ device: AVCaptureDevice, ready: @escaping @Sendable (Bool) -> Void) {
    queue.async { [self] in
      guard let input = try? AVCaptureDeviceInput(device: device), session.canAddInput(input) else {
        ready(false)
        return
      }
      session.sessionPreset = .vga640x480
      session.addInput(input)
      let output = AVCaptureVideoDataOutput()
      output.alwaysDiscardsLateVideoFrames = true
      guard session.canAddOutput(output) else {
        ready(false)
        return
      }
      session.addOutput(output)
      guard let connection = output.connection(with: .video),
        connection.isVideoRotationAngleSupported(90)
      else {
        ready(false)
        return
      }
      connection.videoRotationAngle = 90
      if connection.isVideoMirroringSupported {
        connection.automaticallyAdjustsVideoMirroring = false
        connection.isVideoMirrored = false
      }
      hands.maximumHandCount = 2
      output.setSampleBufferDelegate(self, queue: queue)
      session.startRunning()
      ready(session.isRunning)
    }
  }
  func stop() { queue.async { [self] in if session.isRunning { session.stopRunning() } } }
  private static let handOrder: [VNHumanHandPoseObservation.JointName] = [
    .wrist, .thumbCMC, .thumbMP, .thumbIP, .thumbTip,
    .indexMCP, .indexPIP, .indexDIP, .indexTip, .middleMCP, .middlePIP, .middleDIP, .middleTip,
    .ringMCP, .ringPIP, .ringDIP, .ringTip, .littleMCP, .littlePIP, .littleDIP, .littleTip,
  ]
  func captureOutput(
    _ output: AVCaptureOutput, didOutput sample: CMSampleBuffer,
    from connection: AVCaptureConnection
  ) {
    guard let buffer = CMSampleBufferGetImageBuffer(sample) else { return }
    let handler = VNImageRequestHandler(cvPixelBuffer: buffer, orientation: .up)
    guard (try? handler.perform([body, hands])) != nil,
      let pose = body.results?.first, let joints = try? pose.recognizedPoints(.all)
    else { return }
    let order: [VNHumanBodyPoseObservation.JointName] = [
      .nose, .neck, .leftEye, .rightEye, .leftEar, .rightEar,
      .leftShoulder, .rightShoulder, .leftElbow, .rightElbow, .leftWrist, .rightWrist, .root,
    ]
    guard let l = joints[.leftShoulder], let r = joints[.rightShoulder],
      min(l.confidence, r.confidence) > 0.18
    else { return }
    let aspect = Float(CVPixelBufferGetWidth(buffer)) / Float(CVPixelBufferGetHeight(buffer))
    func vector(_ p: VNRecognizedPoint) -> PosePoint { .init(Float(p.x) * aspect, Float(p.y), 0) }
    func overlay(_ p: VNRecognizedPoint) -> SkeletonOverlayPoint {
      .init(x: 1 - p.x, y: 1 - p.y, confidence: p.confidence)
    }
    let left = vector(l), right = vector(r)
    guard let basis = VisionPoseCaptureMath.shoulderBasis(left: left, right: right) else { return }
    let origin = (left + right) * 0.5
    let width = simd_length(right - left)
    func torso(_ p: VNRecognizedPoint) -> PosePoint { basis.transpose * ((vector(p) - origin) / width) }
    let timestamp = CMSampleBufferGetPresentationTimeStamp(sample).seconds
    guard timestamp.isFinite else { return }
    var f = [Float](repeating: 0, count: 356)
    var bodyOverlay = [SkeletonOverlayPoint]()
    var bodySupport = [MeasurementSupport](repeating: .unknown, count: order.count)
    for (j, key) in order.enumerated() {
      if let p = joints[key], p.confidence > 0.1 {
        CanonicalPoseMath.put(torso(p), &f, 3 * j)
        bodySupport[j] = .measured
        bodyOverlay.append(overlay(p))
      } else if let previous {
        CanonicalPoseMath.put(CanonicalPoseMath.point(previous.features, 3 * j), &f, 3 * j)
      }
    }
    var handOverlays = [[SkeletonOverlayPoint]](repeating: [], count: 2)
    var handSupport = [[MeasurementSupport]](repeating: [], count: 2)
    for observation in hands.results ?? [] {
      guard let points = try? observation.recognizedPoints(.all) else { continue }
      let ordered = Self.handOrder.map { points[$0] }
      guard let wristPoint = ordered[0], wristPoint.confidence > 0.15,
            let middle = ordered[9], middle.confidence > 0.1 else { continue }
      let wrist = torso(wristPoint)
      let side: Int
      switch observation.chirality {
      case .left: side = 0
      case .right: side = 1
      default:
        guard bodySupport[10].isSupported, bodySupport[11].isSupported else { continue }
        side =
          simd_distance(wrist, CanonicalPoseMath.point(f, 30))
            < simd_distance(wrist, CanonicalPoseMath.point(f, 33)) ? 0 : 1
      }
      let start = side == 0 ? 78 : 180
      let mirror = PosePoint(side == 0 ? -1 : 1, 1, 1)
      let forward = (torso(middle) - wrist) * mirror / 0.22
      guard simd_length(forward) > 0.02 else { continue }
      let ey = simd_normalize(forward)
      let ex = PosePoint(ey.y, -ey.x, 0)
      let local: [PosePoint?] = ordered.map { point in
        guard let point, point.confidence > 0.1 else { return nil }
        let relative = (torso(point) - wrist) * mirror / 0.22
        return .init(simd_dot(relative, ex), simd_dot(relative, ey), 0)
      }
      CanonicalPoseMath.put(wrist, &f, 30 + 3 * side)
      bodySupport[10 + side] = .measured
      CanonicalPoseMath.put(ex, &f, start)
      CanonicalPoseMath.put(ey, &f, start + 3)
      for j in 1...20 {
        if let p = local[j] { CanonicalPoseMath.put(p, &f, start + 6 + 3 * (j - 1)) }
      }
      for (index, pair) in CanonicalPoseMath.handDistancePairs.enumerated() {
        if let a = local[pair.0], let b = local[pair.1] { f[start + 66 + index] = simd_distance(a, b) }
      }
      if let index = local[5], let pinky = local[17] {
        let center = (index + pinky) / 3
        for (offset, j) in CanonicalPoseMath.handVelocityJoints[1...5].enumerated() {
          if let tip = local[j] { f[start + 76 + offset] = simd_distance(tip, center) }
        }
      }
      handSupport[side] = local.map { $0 == nil ? .unknown : .measured }
      handOverlays[side] = ordered.map { point in
        point.map(overlay) ?? .init(x: 0, y: 0, confidence: 0)
      }
    }
    let eyes = CanonicalPoseMath.point(f, 9) - CanonicalPoseMath.point(f, 6)
    let hasHead = bodySupport[2].isSupported && bodySupport[3].isSupported && simd_length(eyes) > 0.01
    let ex = hasHead ? simd_normalize(eyes) : PosePoint(1, 0, 0)
    CanonicalPoseMath.put(ex, &f, 282)
    CanonicalPoseMath.put(.init(-ex.y, ex.x, 0), &f, 285)
    let frame = PoseFrame(
      features: f, hasLeftHand: !handOverlays[0].isEmpty, hasRightHand: !handOverlays[1].isEmpty,
      measurementSupport: .init(bodyJoints: bodySupport, leftHandJoints: handSupport[0],
                                rightHandJoints: handSupport[1], head: hasHead ? .derived : .unknown),
      timestampSeconds: timestamp)
    previous = frame
    let detected = handOverlays.flatMap { $0 }
    let confidence =
      detected.reduce(Float(0)) { $0 + $1.confidence } / Float(max(1, detected.count))
    deliver?(
      frame,
      .init(
        bodyPoints: bodyOverlay, leftHandPoints: handOverlays[0], rightHandPoints: handOverlays[1],
        handConfidence: confidence))
  }
}

@MainActor public final class VisionPoseRecorder: NSObject, ObservableObject {
  @Published public private(set) var captureSession: AVCaptureSession?
  @Published public private(set) var liveOverlay = LivePoseOverlay()
  @Published public private(set) var isRecording = false
  @Published public private(set) var isSimulatorFallback = false
  private var generation = 0, frames = [PoseFrame]()
  private var worker: CaptureWorker?, firstTime: Double?
  private var lastObservation: PoseFrame?
  private var completedClip: CanonicalClip?
  var onLimitReached: (() -> Void)?
  private static let maxFrames = 600
  private static let captureFPS = 24.0
  private var demoTask: Task<Void, Never>?
  public func startRecording() {
    guard !isRecording else { return }
    generation += 1
    let gen = generation
    frames = []
    frames.reserveCapacity(Self.maxFrames)
    firstTime = nil
    lastObservation = nil
    completedClip = nil
    liveOverlay = .init()
    isRecording = true
    isSimulatorFallback = false
    guard
      let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .front)
    else {
      isSimulatorFallback = true
      startDemoStream(generation: gen)
      return
    }
    Task {
      let allowed = await AVCaptureDevice.requestAccess(for: .video)
      guard generation == gen else { return }
      guard allowed else {
        isRecording = false
        return
      }
      let w = CaptureWorker()
      worker = w
      w.deliver = { [weak self] frame, overlay in
        Task { @MainActor in
          guard let self, self.generation == gen, self.isRecording else { return }
          self.ingest(frame, overlay: overlay)
        }
      }
      w.start(device) { [weak self] ok in
        Task { @MainActor in
          guard let self, self.generation == gen else { return }
          self.captureSession = ok ? self.worker?.session : nil
          if !ok { self.isRecording = false }
        }
      }
    }
  }
  private func ingest(_ frame: PoseFrame, overlay: LivePoseOverlay) {
    guard let time = frame.timestampSeconds else { return }
    let origin = firstTime ?? time
    if let last = lastObservation?.timestampSeconds, time - origin <= last { return }
    firstTime = origin
    var observation = frame
    observation.timestampSeconds = time - origin
    let currentTime = time - origin
    while frames.count < Self.maxFrames {
      let target = Double(frames.count) / Self.captureFPS
      guard target <= currentTime + 1e-8 else { break }
      var sample = lastObservation.map {
        VisionPoseCaptureMath.resample($0, observation, at: target)
      } ?? observation
      sample.timestampSeconds = target
      frames.append(MotionRefiner.recomputeVelocities(sample, previous: frames.last, fps: Self.captureFPS))
    }
    lastObservation = observation
    liveOverlay = overlay
    liveOverlay.frameCount = frames.count
    if frames.count == Self.maxFrames { completeAtLimit() }
  }

  private func completeAtLimit() {
    completedClip = finishRecording()
    onLimitReached?()
  }

  private func startDemoStream(generation gen: Int) {
    let clip = StarterClips.hello
    demoTask = Task { [weak self] in
      for i in 0..<Self.maxFrames {
        guard let self, self.generation == gen, !Task.isCancelled else { return }
        let frame = clip.frames[i % clip.frames.count]
        guard let pose = CanonicalPoseMath.rigPose(frame: frame, clip: clip) else { return }
        func project(_ point: PosePoint) -> SkeletonOverlayPoint {
          .init(x: CGFloat(0.5 + point.x * 0.39), y: CGFloat(0.42 - point.y * 0.38), confidence: 1)
        }
        self.frames.append(frame)
        self.liveOverlay = .init(
          bodyPoints: pose.body.map(project), leftHandPoints: (pose.left ?? []).map(project),
          rightHandPoints: (pose.right ?? []).map(project), frameCount: i + 1, handConfidence: 1)
        if self.frames.count == Self.maxFrames {
          self.completeAtLimit()
          return
        }
        do { try await Task.sleep(for: .milliseconds(1000.0 / Self.captureFPS)) } catch { return }
      }
    }
  }
  public func stopRecording() -> CanonicalClip? {
    if let completedClip {
      self.completedClip = nil
      return completedClip
    }
    return finishRecording()
  }

  private func finishRecording() -> CanonicalClip? {
    guard isRecording else { return nil }
    generation += 1
    isRecording = false
    demoTask?.cancel()
    demoTask = nil
    worker?.stop()
    worker = nil
    captureSession = nil
    if isSimulatorFallback {
      var clip = captureDemoClip(signLanguage: .hksl, writtenScript: .zhHantHK)
      if frames.count > 1 {
        clip.frames = frames
        clip.durationSeconds = Double(frames.count) / 24
      }
      return clip
    }
    guard !frames.isEmpty else { return nil }
    return .init(
      id: UUID().uuidString, signLanguage: "hksl", writtenScript: "zh-Hant-HK", frames: frames,
      source: "vision-camera", origin: .capture)
  }
  public func captureDemoClip(signLanguage: SignLanguage, writtenScript: WrittenScript)
    -> CanonicalClip
  {
    var clip = StarterClips.hello
    clip.id = UUID().uuidString
    clip.source = "simulated-capture"
    clip.origin = .diagnostic
    clip.signLanguage = signLanguage.rawValue
    clip.writtenScript = writtenScript.rawValue
    return clip
  }
}
