import * as T from "three";
import type { RigPose } from "./motion.js";

const up = new T.Vector3(0, 1, 0);
function segment(mesh: T.Mesh, a: T.Vector3, b: T.Vector3, radius: number) {
  const direction = new T.Vector3().subVectors(b, a);
  mesh.position.copy(a).lerp(b, 0.5);
  mesh.scale.set(radius, direction.length(), radius);
  if (direction.lengthSq() > 0)
    mesh.quaternion.setFromUnitVectors(up, direction.normalize());
}

export function proceduralRig() {
  const group = new T.Group();
  const sphere = new T.SphereGeometry(1, 24, 16),
    cylinder = new T.CylinderGeometry(1, 1, 1, 12);
  const material = (color: number) =>
    new T.MeshStandardMaterial({ color, roughness: 0.85, side: T.DoubleSide });
  const shirt = material(0x234e55),
    skin = material(0xe6ac80),
    ink = material(0x342a31),
    hair = material(0x423239),
    lip = material(0x8b4842);
  function oval(
    parent: T.Group,
    mat: T.Material,
    x: number,
    y: number,
    z: number,
    sx: number,
    sy: number,
    sz: number,
  ) {
    const mesh = new T.Mesh(sphere, mat);
    mesh.position.set(x, y, z);
    mesh.scale.set(sx, sy, sz);
    parent.add(mesh);
    return mesh;
  }
  function rod(parent: T.Group, mat: T.Material) {
    const m = new T.Mesh(cylinder, mat);
    parent.add(m);
    return m;
  }
  const torso = oval(group, shirt, 0, -0.58, -0.05, 0.55, 0.78, 0.23);
  const chest = oval(group, shirt, 0, -0.13, -0.035, 0.54, 0.28, 0.22);
  const neck = rod(group, skin),
    head = new T.Group();
  group.add(head);
  oval(head, skin, 0, 0, 0, 0.225, 0.285, 0.21);
  oval(head, hair, 0, 0.19, -0.025, 0.223, 0.13, 0.204);
  oval(head, skin, 0, -0.004, 0.197, 0.038, 0.05, 0.039);
  const brows = [-1, 1].map((s) =>
    oval(head, ink, s * 0.086, 0.085, 0.193, 0.057, 0.012, 0.013),
  );
  const eyes = [-1, 1].map((s) =>
    oval(head, ink, s * 0.082, 0.03, 0.195, 0.024, 0.025, 0.015),
  );
  const mouth = oval(head, lip, 0, -0.108, 0.193, 0.06, 0.012, 0.012);
  function arm() {
    const upper = rod(group, shirt),
      lower = rod(group, shirt);
    const elbow = oval(group, shirt, 0, 0, 0, 0.087, 0.087, 0.087);
    const hand = new T.Group();
    group.add(hand);
    const palmGeometry = new T.BufferGeometry();
    palmGeometry.setAttribute(
      "position",
      new T.BufferAttribute(new Float32Array(6 * 3), 3),
    );
    palmGeometry.setIndex([0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 5]);
    const palm = new T.Mesh(palmGeometry, skin);
    palm.frustumCulled = false;
    hand.add(palm);
    const bones = Array.from({ length: 20 }, () => rod(hand, skin));
    const joints = Array.from({ length: 20 }, () =>
      oval(hand, skin, 0, 0, 0, 0.019, 0.019, 0.019),
    );
    return { upper, lower, elbow, hand, palmGeometry, bones, joints };
  }
  const arms = [arm(), arm()];
  return {
    group,
    update(p: RigPose) {
      const b = p.body;
      torso.position.copy(b[6]).lerp(b[7], 0.5).lerp(b[12], 0.48);
      torso.position.z -= 0.05;
      chest.position.copy(b[6]).lerp(b[7], 0.5);
      chest.position.y -= 0.12;
      chest.position.z -= 0.04;
      head.position.copy(b[2]).lerp(b[3], 0.5);
      head.position.y -= 0.03;
      head.position.z -= 0.16;
      head.quaternion.copy(p.rotation);
      segment(
        neck,
        b[1].clone().addScaledVector(up, -0.15),
        head.position,
        0.11,
      );
      const f = p.face;
      brows.forEach((m, i) => {
        const outer = i === 0 ? f.browOuterUpRight : f.browOuterUpLeft,
          down = i === 0 ? f.browDownRight : f.browDownLeft;
        m.position.y = 0.085 + 0.047 * (outer + f.browInnerUp) - 0.035 * down;
        m.rotation.z =
          (i === 0 ? 1 : -1) * (0.35 * (f.browInnerUp - outer) - 0.45 * down);
        const blink = i === 0 ? f.eyeBlinkRight : f.eyeBlinkLeft,
          wide = i === 0 ? f.eyeWideRight : f.eyeWideLeft;
        eyes[i].scale.y = 0.025 * (1 - 0.92 * blink + 0.45 * wide);
      });
      mouth.scale.x =
        0.06 *
        (1 +
          0.4 * (f.mouthSmileLeft + f.mouthSmileRight) -
          0.55 * f.mouthPucker);
      mouth.scale.y =
        0.012 + 0.04 * f.jawOpen * (1 - f.mouthClose) + 0.012 * f.mouthPucker;
      arms.forEach((a, i) => {
        segment(a.upper, b[6 + i], b[8 + i], 0.098);
        segment(a.lower, b[8 + i], b[10 + i], 0.074);
        a.elbow.position.copy(b[8 + i]);
        const points = i === 0 ? p.left : p.right;
        a.hand.visible = !!points;
        if (!points) return;
        const positions = a.palmGeometry.getAttribute("position");
        [0, 1, 5, 9, 13, 17].forEach((idx, j) =>
          positions.setXYZ(j, points[idx].x, points[idx].y, points[idx].z),
        );
        positions.needsUpdate = true;
        a.palmGeometry.computeVertexNormals();
        for (let j = 0; j < 20; j++) {
          const root = j % 4 === 0,
            r = root ? 0.026 : 0.018;
          segment(a.bones[j], points[root ? 0 : j], points[j + 1], r);
          a.joints[j].position.copy(points[j + 1]);
          a.joints[j].scale.setScalar(r);
        }
      });
    },
  };
}
