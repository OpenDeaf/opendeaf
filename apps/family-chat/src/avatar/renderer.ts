import * as T from "three";
import {
  MOTION_FPS,
  type CanonicalPoseClip,
  type MotionChunk,
  type MotionFrame,
} from "@opendeaf/pose";
import {
  blendPoses,
  durationMs,
  enforceBiomechanics,
  interpolatePose,
  minimumJerk,
  playbackTime,
  rigPose,
  type PlaybackSpeed,
} from "./motion.js";
import { proceduralRig } from "./rig.js";
import {
  interpolateMotionV3Frame,
  loadVrm,
  loadVrmFromUrl,
} from "./vrm.js";

export class SignAvatarRenderer {
  private readonly webgl: T.WebGLRenderer;
  private readonly scene = new T.Scene();
  private readonly camera = new T.OrthographicCamera(
    -1.5,
    1.5,
    1.1,
    -1.1,
    0.01,
    20,
  );
  private readonly rig = proceduralRig();
  private vrm?: Awaited<ReturnType<typeof loadVrm>>;
  private vrmAbort?: AbortController;
  private clips: CanonicalPoseClip[] = [];
  private motionV3Frames: readonly MotionFrame[] = [];
  private raf = 0;
  private last = 0;
  private observer: ResizeObserver;
  private disposed = false;
  private generation = 0;
  timeMs = 0;
  speed: PlaybackSpeed = 1;
  playing = false;
  onFrame?: (timeMs: number, playing: boolean) => void;
  constructor(readonly canvas: HTMLCanvasElement) {
    this.webgl = new T.WebGLRenderer({
      canvas,
      antialias: true,
      alpha: false,
      preserveDrawingBuffer: true,
    });
    this.webgl.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.scene.background = new T.Color(0xe5ede6);
    this.scene.add(this.rig.group);
    this.scene.add(new T.HemisphereLight(0xfffaf0, 0xd1d9d4, 2.15));
    const key = new T.DirectionalLight(0xfff2db, 1.8);
    key.position.set(-2, 3, 4);
    this.scene.add(key);
    this.setAngle(false);
    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(canvas);
    this.resize();
  }
  private resize() {
    const w = Math.max(1, this.canvas.clientWidth),
      h = Math.max(1, this.canvas.clientHeight),
      aspect = w / h;
    const half = Math.max(1.17, 1.45 / aspect);
    this.camera.left = -half * aspect;
    this.camera.right = half * aspect;
    this.camera.top = half;
    this.camera.bottom = -half;
    this.camera.updateProjectionMatrix();
    this.webgl.setSize(w, h, false);
    this.draw(0);
  }
  setAngle(angled: boolean) {
    const rad = angled ? Math.PI / 12 : 0;
    this.camera.position.set(Math.sin(rad) * 4, -0.13, Math.cos(rad) * 4);
    this.camera.lookAt(0, -0.13, 0);
    this.draw(0);
  }
  private draw(dt: number) {
    if (this.motionV3Frames.length > 0 && this.vrm) {
      const pos = Math.max(
        0,
        Math.min(
          this.motionV3Frames.length - 1,
          (this.timeMs * MOTION_FPS) / 1000,
        ),
      );
      const idx = Math.floor(pos);
      const frac = pos - idx;
      const a = this.motionV3Frames[idx];
      const b =
        this.motionV3Frames[Math.min(idx + 1, this.motionV3Frames.length - 1)];
      const frame = frac > 0 ? interpolateMotionV3Frame(a, b, frac) : a;
      this.vrm.updateMotionV3(frame, dt);
      this.webgl.render(this.scene, this.camera);
      return;
    }

    let offset = this.timeMs;
    for (const [i, clip] of this.clips.entries()) {
      const dur = durationMs(clip);
      if (offset >= dur && i + 1 < this.clips.length) {
        offset -= dur;
        continue;
      }
      let pose = interpolatePose(clip, offset);
      if (!pose) break;
      const blendMs = Math.min(180, dur * 0.25);
      if (i + 1 < this.clips.length && dur - offset < blendMs && blendMs > 1) {
        const nextPose = interpolatePose(this.clips[i + 1], 0);
        if (nextPose) {
          const s = minimumJerk(0.5 * (1 - (dur - offset) / blendMs));
          pose = blendPoses(pose, nextPose, s, offset);
        }
      } else if (i > 0 && offset < blendMs && blendMs > 1) {
        const prevClip = this.clips[i - 1];
        const prevPose = interpolatePose(prevClip, durationMs(prevClip));
        if (prevPose) {
          const s = minimumJerk(0.5 + 0.5 * (offset / blendMs));
          pose = blendPoses(prevPose, pose, s, offset);
        }
      }
      const p = enforceBiomechanics(
        rigPose(pose, clip.normalization),
        this.vrm?.armLengths,
      );
      if (this.vrm) this.vrm.update(p, dt);
      else this.rig.update(p);
      break;
    }
    this.webgl.render(this.scene, this.camera);
  }
  setClip(clip: CanonicalPoseClip) {
    this.setSequence([clip]);
  }
  setSequence(clips: CanonicalPoseClip[]) {
    this.pause();
    this.motionV3Frames = [];
    this.clips = clips;
    this.scrub(0);
  }
  setMotionV3Chunk(chunk: MotionChunk) {
    this.setMotionV3Frames(chunk.frames);
  }
  setMotionV3Frames(frames: readonly MotionFrame[]) {
    this.pause();
    this.clips = [];
    this.motionV3Frames = frames;
    this.scrub(0);
  }
  get duration() {
    if (this.motionV3Frames.length > 0) {
      return (this.motionV3Frames.length * 1000) / MOTION_FPS;
    }
    return this.clips.reduce((t, c) => t + durationMs(c), 0);
  }
  scrub(ms: number) {
    this.timeMs = Math.max(0, Math.min(this.duration, ms));
    this.draw(0);
    this.onFrame?.(this.timeMs, this.playing);
  }
  play() {
    if (
      (!this.clips.length && !this.motionV3Frames.length) ||
      this.playing ||
      this.disposed
    )
      return;
    if (this.timeMs >= this.duration) this.scrub(0);
    this.playing = true;
    this.last = performance.now();
    const tick = (now: number) => {
      if (!this.playing) return;
      const dt = now - this.last;
      this.last = now;
      this.timeMs = playbackTime(this.timeMs, dt, this.speed, this.duration);
      this.draw(dt / 1000);
      this.playing = this.timeMs < this.duration;
      this.onFrame?.(this.timeMs, this.playing);
      if (this.playing) this.raf = requestAnimationFrame(tick);
    };
    this.raf = requestAnimationFrame(tick);
  }
  pause() {
    this.playing = false;
    cancelAnimationFrame(this.raf);
    this.onFrame?.(this.timeMs, false);
  }
  private installVrm(
    model: Awaited<ReturnType<typeof loadVrmFromUrl>>,
    generation: number,
  ) {
    if (this.disposed || generation !== this.generation) {
      model.dispose();
      return false;
    }
    if (this.vrm) {
      this.scene.remove(this.vrm.group);
      this.vrm.dispose();
    }
    this.vrm = model;
    this.rig.group.visible = false;
    this.scene.add(model.group);
    this.draw(0);
    return true;
  }
  clearVRM() {
    this.generation++;
    this.vrmAbort?.abort();
    this.vrmAbort = undefined;
    if (this.vrm) {
      this.scene.remove(this.vrm.group);
      this.vrm.dispose();
      this.vrm = undefined;
    }
    this.rig.group.visible = true;
    this.draw(0);
  }
  async loadVRM(file: File) {
    const generation = ++this.generation;
    this.vrmAbort?.abort();
    this.vrmAbort = undefined;
    const model = await loadVrm(file);
    this.installVrm(model, generation);
  }
  async loadVRMFromURL(url: string) {
    const generation = ++this.generation;
    this.vrmAbort?.abort();
    const controller = new AbortController();
    this.vrmAbort = controller;
    const model = await loadVrmFromUrl(
      url,
      controller.signal,
    );
    this.installVrm(model, generation);
  }
  dispose() {
    this.disposed = true;
    this.onFrame = undefined;
    this.vrmAbort?.abort();
    this.pause();
    this.observer.disconnect();
    this.vrm?.dispose();
    const geometries = new Set<T.BufferGeometry>(),
      materials = new Set<T.Material>();
    this.rig.group.traverse((obj) => {
      if (obj instanceof T.Mesh) {
        geometries.add(obj.geometry);
        for (const m of [obj.material].flat()) materials.add(m);
      }
    });
    geometries.forEach((g) => g.dispose());
    materials.forEach((m) => m.dispose());
    this.webgl.dispose();
  }
}
