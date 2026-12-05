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

private final class CaptureWorker: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate,
  @unchecked Sendable
{
  let session = AVCaptureSession()
  private let queue = DispatchQueue(label: "org.opendeaf.camera")
  private let body = VNDetectHumanBodyPoseRequest(), hands = VNDetectHumanHandPoseRequest()
  var deliver: (@Sendable (PoseFrame, LivePoseOverlay, Double) -> Void)?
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
    let origin = (vector(l) + vector(r)) / 2
    let axis = vector(r) - vector(l)
    let width = simd_length(axis)
    guard width > 0.02 else { return }
    let x = axis / width
    var y = PosePoint(-x.y, x.x, 0)
    if y.y < 0 { y = -y }
    func torso(_ p: VNRecognizedPoint) -> PosePoint {
      let d = (vector(p) - origin) / width
      return .init(simd_dot(x, d), simd_dot(y, d), 0)
    }
    var f = [Float](repeating: 0, count: 356)
    var bodyOverlay = [SkeletonOverlayPoint]()
    for (j, key) in order.enumerated() {
      if let p = joints[key], p.confidence > 0.1 {
        CanonicalPoseMath.put(torso(p), &f, 3 * j)
        bodyOverlay.append(overlay(p))
      } else if let previous {
        CanonicalPoseMath.put(CanonicalPoseMath.point(previous.features, 3 * j), &f, 3 * j)
      }
    }
    var handOverlays = [[SkeletonOverlayPoint]](repeating: [], count: 2)
    for observation in hands.results ?? [] {
      guard let points = try? observation.recognizedPoints(.all) else { continue }
      let ordered = Self.handOrder.compactMap { points[$0] }
      guard ordered.count == 21, ordered[0].confidence > 0.15 else { continue }
      let wrist = torso(ordered[0])
      let side: Int
      switch observation.chirality {
      case .left: side = 0
      case .right: side = 1
      default:
        side =
          simd_distance(wrist, CanonicalPoseMath.point(f, 30))
            < simd_distance(wrist, CanonicalPoseMath.point(f, 33)) ? 0 : 1
      }
      let start = side == 0 ? 78 : 180
      let mirror = PosePoint(side == 0 ? -1 : 1, 1, 1)
      let rel = ordered.map { (torso($0) - wrist) * mirror / 0.22 }
      guard simd_length(rel[9]) > 0.02 else { continue }
      let ey = simd_normalize(rel[9])
      let ex = PosePoint(ey.y, -ey.x, 0)
      let local: [PosePoint] = rel.map { .init(simd_dot($0, ex), simd_dot($0, ey), 0) }
      CanonicalPoseMath.put(wrist, &f, 30 + 3 * side)
      CanonicalPoseMath.put(ex, &f, start)
      CanonicalPoseMath.put(ey, &f, start + 3)
      for j in 1...20 { CanonicalPoseMath.put(local[j], &f, start + 6 + 3 * (j - 1)) }
      let tips = [4, 8, 12, 16, 20]
      let center = (local[5] + local[17]) / 3
      var k = start + 66
      for (i, a) in tips.enumerated() {
        for b in tips.dropFirst(i + 1) {
          f[k] = simd_distance(local[a], local[b])
          k += 1
        }
      }
      for a in tips {
        f[k] = simd_distance(local[a], center)
        k += 1
      }
      if let previous, side == 0 ? previous.hasLeftHand : previous.hasRightHand {
        for (i, j) in ([0] + tips + [9]).enumerated() {
          let pos = j == 0 ? 30 + 3 * side : start + 6 + 3 * (j - 1)
          CanonicalPoseMath.put(
            CanonicalPoseMath.point(f, pos) - CanonicalPoseMath.point(previous.features, pos), &f,
            start + 81 + 3 * i)
        }
      }
      handOverlays[side] = ordered.map(overlay)
    }
    let eyes = CanonicalPoseMath.point(f, 9) - CanonicalPoseMath.point(f, 6)
    let ex = simd_length(eyes) > 0.01 ? simd_normalize(eyes) : PosePoint(1, 0, 0)
    CanonicalPoseMath.put(ex, &f, 282)
    CanonicalPoseMath.put(.init(-ex.y, ex.x, 0), &f, 285)
    if let prev = previous {
      for i in 0..<39 { f[39 + i] = f[i] - prev.features[i] }
      for i in 0..<6 { f[288 + i] = f[282 + i] - prev.features[282 + i] }
    }
    let frame = PoseFrame(
      features: f, hasLeftHand: !handOverlays[0].isEmpty, hasRightHand: !handOverlays[1].isEmpty)
    previous = frame
    let detected = handOverlays.flatMap { $0 }
    let confidence =
      detected.reduce(Float(0)) { $0 + $1.confidence } / Float(max(1, detected.count))
    deliver?(
      frame,
      .init(
        bodyPoints: bodyOverlay, leftHandPoints: handOverlays[0], rightHandPoints: handOverlays[1],
        handConfidence: confidence),
      CMSampleBufferGetPresentationTimeStamp(sample).seconds)
  }
}

@MainActor public final class VisionPoseRecorder: NSObject, ObservableObject {
  @Published public private(set) var captureSession: AVCaptureSession?
  @Published public private(set) var liveOverlay = LivePoseOverlay()
  @Published public private(set) var isRecording = false
  @Published public private(set) var isSimulatorFallback = false
  private var generation = 0, frames = [PoseFrame]()
  private var worker: CaptureWorker?, firstTime: Double?
  private var demoTask: Task<Void, Never>?
  public func startRecording() {
    guard !isRecording else { return }
    generation += 1
    let gen = generation
    frames = []
    firstTime = nil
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
      w.deliver = { [weak self] frame, overlay, time in
        Task { @MainActor in
          guard let self, self.generation == gen, self.isRecording, time.isFinite else { return }
          self.firstTime = self.firstTime ?? time
          let elapsed = max(0, min(25, time - (self.firstTime ?? time)))
          let target = min(600, Int((elapsed * 24).rounded()) + 1)
          guard target > self.frames.count else { return }
          let fill = self.frames.last ?? frame
          self.frames.append(contentsOf: repeatElement(fill, count: target - self.frames.count - 1))
          self.frames.append(frame)
          self.liveOverlay = overlay
          self.liveOverlay.frameCount = target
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
  private func startDemoStream(generation gen: Int) {
    let clip = StarterClips.hello
    demoTask = Task { [weak self] in
      for i in 0..<600 {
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
        do { try await Task.sleep(for: .milliseconds(1000.0 / 24)) } catch { return }
      }
    }
  }
  public func stopRecording() -> CanonicalClip? {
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
      source: "vision-camera")
  }
  public func captureDemoClip(signLanguage: SignLanguage, writtenScript: WrittenScript)
    -> CanonicalClip
  {
    var clip = StarterClips.hello
    clip.id = UUID().uuidString
    clip.source = "simulated-capture"
    clip.signLanguage = signLanguage.rawValue
    clip.writtenScript = writtenScript.rawValue
    return clip
  }
}
