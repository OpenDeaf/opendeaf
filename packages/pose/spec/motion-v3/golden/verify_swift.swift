// Run after MotionWireV3.swift in the same Swift script; wire.md gives the command.
import Foundation

private struct ExpectedChunk: Decodable {
  let stream_id: UUID
  let first_frame_index, metadata_revision: UInt32
  let final: Bool
  let frames: [ExpectedFrame]
}

private struct ExpectedFrame: Decodable {
  let root: [Float]
  let rotations: [[Double]]
  let face: [Double]
  let contact_word: UInt16
  let bone_mask, face_mask: String

  func frame() -> MotionWireV3.Frame {
    let r = rotations.map { col in
      MotionWireV3.Rotation6D(.init(col[0], col[1], col[2]), .init(col[3], col[4], col[5]))
    }
    return .init(root: SIMD3(root), rotations: r, face: face, contactWord: contact_word,
                 boneMask: UInt64(bone_mask.dropFirst(2), radix: 16)!,
                 faceMask: UInt64(face_mask.dropFirst(2), radix: 16)!)
  }
}

let directory = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
let files = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
  .filter { $0.pathExtension == "od3m" }
var valid = 0, diag = 0, invalid = 0, frameCount = 0
for url in files {
  let binary = try Data(contentsOf: url)
  if url.lastPathComponent.hasPrefix("invalid_") {
    do {
      _ = try MotionWireV3.decodeChunk(binary)
      fatalError("Accepted malformed " + url.lastPathComponent)
    } catch is MotionWireV3.WireError {
      invalid += 1
    }
    continue
  }
  if url.lastPathComponent.hasPrefix("diag_") {
    let decoded = try MotionWireV3.decodeChunk(binary)
    precondition(decoded.frames.count == 60 && decoded.final)
    let roundTrip = try MotionWireV3.encodeChunk(decoded)
    precondition(roundTrip == binary)
    diag += 1
    continue
  }
  let json = try Data(contentsOf: url.deletingPathExtension().appendingPathExtension("json"))
  let reference = try JSONDecoder().decode(ExpectedChunk.self, from: json)
  let frames = reference.frames.map { $0.frame() }
  let expected = MotionWireV3.Chunk(streamID: reference.stream_id, firstFrameIndex: reference.first_frame_index,
                                    metadataRevision: reference.metadata_revision, final: reference.final, frames: frames)
  let fromModel = try MotionWireV3.encodeChunk(expected)
  precondition(fromModel == binary)
  // Exercise nonzero Data.startIndex and misalignment in a borrowed WebSocket payload.
  let slice = (Data([0xff]) + binary).dropFirst()
  let decoded = try MotionWireV3.decodeChunk(slice)
  precondition(decoded.streamID == expected.streamID && decoded.firstFrameIndex == expected.firstFrameIndex)
  precondition(decoded.metadataRevision == expected.metadataRevision && decoded.final == expected.final)
  precondition(decoded.frames.count == frames.count)
  for (i, pair) in zip(decoded.frames, frames).enumerated() {
    let (actual, ref) = pair
    precondition(actual.root == ref.root && actual.rotations == ref.rotations && actual.face == ref.face)
    precondition(actual.contactWord == ref.contactWord && actual.boneMask == ref.boneMask && actual.faceMask == ref.faceMask)
    let start = 40 + 800*i
    let rawFrame = binary[start..<(start + 800)]
    let exactFrame = try MotionWireV3.encodeFrame(MotionWireV3.decodeFrame(rawFrame))
    precondition(exactFrame == rawFrame)
  }
  let fromBinary = try MotionWireV3.encodeChunk(decoded)
  precondition(fromBinary == binary)
  frameCount += frames.count
  valid += 1
}

// Quantization of native Double inputs around ties (no intermediate binary32 rounding).
var precision = MotionWireV3.Frame()
precision.faceMask = 3
precision.face[0] = 0.5 + pow(2.0, -12.0)
precision.face[1] = precision.face[0] + pow(2.0, -45.0)
let encoded = try MotionWireV3.encodeFrame(precision)
precondition(encoded[672..<676].elementsEqual([0, 0x38, 1, 0x38]))
let matrix = try MotionWireV3.Rotation6D(.init(0,2,0), .init(-2,3,0)).matrix()
precondition(matrix.columns.0 == .init(0,1,0) && matrix.columns.1 == .init(-1,0,0))
let halfTurn = try MotionWireV3.slerp(.init(ix: 0, iy: 0, iz: 0, r: 1), .init(ix: 0, iy: 0, iz: 1, r: 0), t: 0.5)
precondition(abs(halfTurn.real - sqrt(0.5)) < 1e-12)
let stamp = try MotionWireV3.frameTimeUs(t0Us: (1 << 53) - 1, frameIndex: .max)
precondition(stamp == 9007199254740991 + 143165576500000)
precondition(valid == 2 && diag == 4 && frameCount == 6 && invalid >= 20)
print("Swift verified \(valid) golden chunks, \(diag) diagnostic chunks, \(frameCount) golden frames and \(invalid) malformed chunks")
