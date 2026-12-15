import * as THREE from "three";

export interface HumanRigHandles {
  root: THREE.Group;
  xrayGroup: THREE.Group;
  update: (
    keypoints: Record<string, [number, number, number]>,
    orientation: {
      yaw_rad: number;
      pitch_rad: number;
      gaze_x: number;
      gaze_y: number;
      gaze_z: number;
    },
    showXray: boolean
  ) => void;
}

const UP = new THREE.Vector3(0, 1, 0);

function toThree(pos: [number, number, number]): THREE.Vector3 {
  return new THREE.Vector3(pos[0], pos[2], -pos[1]);
}

function orientBetweenY(
  obj: THREE.Object3D,
  a: THREE.Vector3,
  b: THREE.Vector3,
  radiusScale = 1.0
): number {
  const diff = new THREE.Vector3().subVectors(b, a);
  const len = Math.max(diff.length(), 0.01);
  obj.position.copy(a).addScaledVector(diff, 0.5);
  obj.scale.set(radiusScale, len, radiusScale);
  obj.quaternion.setFromUnitVectors(UP, diff.normalize());
  return len;
}

function makeCapsuleMesh(
  radiusTop: number,
  radiusBot: number,
  height: number,
  mat: THREE.Material,
  radialSegs = 20
): THREE.Mesh {
  const geo = new THREE.CylinderGeometry(radiusTop, radiusBot, height, radialSegs);
  const mesh = new THREE.Mesh(geo, mat);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

function makeBasisQuaternion(forward: THREE.Vector3, hintUp: THREE.Vector3 = UP): THREE.Quaternion {
  const colZ = forward.clone().normalize();
  if (colZ.lengthSq() < 1e-6) {
    colZ.set(-1, 0, 0);
  }
  let colX = new THREE.Vector3().crossVectors(hintUp, colZ);
  if (colX.lengthSq() < 1e-5) {
    colX = new THREE.Vector3(0, 0, 1);
  } else {
    colX.normalize();
  }
  const colY = new THREE.Vector3().crossVectors(colZ, colX).normalize();
  const mat = new THREE.Matrix4().makeBasis(colX, colY, colZ);
  return new THREE.Quaternion().setFromRotationMatrix(mat);
}

function buildHandGroup(
  skinMat: THREE.Material,
  palmShadeMat: THREE.Material,
  sideSign: 1 | -1
): THREE.Group {
  // Local +Y = forearm -> fingertips direction, local +Z = dorsal/back of hand
  const g = new THREE.Group();

  const wristBridge = new THREE.Mesh(new THREE.SphereGeometry(0.027, 14, 14), skinMat);
  wristBridge.castShadow = true;
  g.add(wristBridge);

  const palm = new THREE.Mesh(new THREE.BoxGeometry(0.068, 0.076, 0.025), palmShadeMat);
  palm.position.set(0, 0.038, 0);
  palm.castShadow = true;
  palm.receiveShadow = true;
  g.add(palm);

  const fingerOffsets = [-0.024, -0.008, 0.009, 0.024];
  const fingerLengths = [0.056, 0.062, 0.058, 0.048];
  fingerOffsets.forEach((xOff, i) => {
    const fLen = fingerLengths[i];
    const finger = makeCapsuleMesh(0.0068, 0.0082, fLen, skinMat, 10);
    finger.position.set(xOff, 0.076 + fLen * 0.45, -0.006);
    finger.rotation.x = -0.28; // natural relaxed slight curl
    g.add(finger);

    const tip = new THREE.Mesh(new THREE.SphereGeometry(0.007, 10, 10), skinMat);
    tip.position.set(xOff, 0.076 + fLen * 0.88, -0.013);
    tip.castShadow = true;
    g.add(tip);
  });

  // Opposable thumb on medial/inner edge
  const thumb = makeCapsuleMesh(0.008, 0.01, 0.048, skinMat, 10);
  thumb.position.set(sideSign * 0.036, 0.036, -0.008);
  thumb.rotation.z = -sideSign * 0.58;
  thumb.rotation.x = -0.22;
  g.add(thumb);

  return g;
}

export function createRealisticHumanRig(): HumanRigHandles {
  const root = new THREE.Group();
  const xrayGroup = new THREE.Group();
  xrayGroup.visible = false;
  root.add(xrayGroup);

  // Realistic materials
  const skinMat = new THREE.MeshPhysicalMaterial({
    color: 0xd9a282,
    roughness: 0.54,
    metalness: 0.02,
    clearcoat: 0.08,
    clearcoatRoughness: 0.65,
    sheen: 0.28,
    sheenColor: new THREE.Color(0xf6d1ba),
  });
  const palmShadeMat = new THREE.MeshPhysicalMaterial({
    color: 0xcf9473,
    roughness: 0.58,
    metalness: 0.02,
    sheen: 0.2,
    sheenColor: new THREE.Color(0xf0bfa4),
  });
  const hairMat = new THREE.MeshStandardMaterial({
    color: 0x1c1512,
    roughness: 0.86,
    metalness: 0.05,
  });
  const scleraMat = new THREE.MeshStandardMaterial({ color: 0xf8fafc, roughness: 0.2 });
  const irisMat = new THREE.MeshStandardMaterial({ color: 0x261d17, roughness: 0.25 });
  const lipMat = new THREE.MeshStandardMaterial({ color: 0xb57564, roughness: 0.55 });

  const shirtMat = new THREE.MeshStandardMaterial({
    color: 0x243244,
    roughness: 0.78,
    metalness: 0.05,
  });
  const shirtAccentMat = new THREE.MeshStandardMaterial({
    color: 0x334155,
    roughness: 0.72,
    metalness: 0.08,
  });
  const trouserMat = new THREE.MeshStandardMaterial({
    color: 0x161c26,
    roughness: 0.82,
    metalness: 0.04,
  });
  const stoolMat = new THREE.MeshStandardMaterial({
    color: 0x1e2530,
    roughness: 0.45,
    metalness: 0.55,
  });
  const stoolPadMat = new THREE.MeshStandardMaterial({
    color: 0x111827,
    roughness: 0.7,
    metalness: 0.1,
  });

  // --- Workshop Stool & Seated Lower Body (grounded at pelvis) ---
  const lowerBodyGroup = new THREE.Group();
  root.add(lowerBodyGroup);

  const stoolCushion = makeCapsuleMesh(0.18, 0.19, 0.055, stoolPadMat, 24);
  stoolCushion.position.set(0.02, -0.055, 0);
  lowerBodyGroup.add(stoolCushion);

  const stoolCol = makeCapsuleMesh(0.026, 0.03, 0.54, stoolMat, 16);
  stoolCol.position.set(0.02, -0.34, 0);
  lowerBodyGroup.add(stoolCol);

  const stoolBase = makeCapsuleMesh(0.08, 0.22, 0.035, stoolMat, 20);
  stoolBase.position.set(0.02, -0.60, 0);
  lowerBodyGroup.add(stoolBase);

  const pelvisMesh = new THREE.Mesh(new THREE.SphereGeometry(0.115, 18, 16), trouserMat);
  pelvisMesh.scale.set(0.95, 0.78, 1.18);
  pelvisMesh.castShadow = true;
  lowerBodyGroup.add(pelvisMesh);

  [-0.088, 0.088].forEach((zOff) => {
    const thigh = makeCapsuleMesh(0.072, 0.058, 0.34, trouserMat, 16);
    thigh.position.set(-0.15, -0.03, zOff);
    thigh.rotation.z = Math.PI / 2 - 0.12;
    lowerBodyGroup.add(thigh);

    const shin = makeCapsuleMesh(0.055, 0.044, 0.42, trouserMat, 16);
    shin.position.set(-0.29, -0.26, zOff);
    lowerBodyGroup.add(shin);
  });

  // --- Torso Group (oriented by torso yaw & spine pitch) ---
  const torsoGroup = new THREE.Group();
  root.add(torsoGroup);

  const abdomen = makeCapsuleMesh(0.118, 0.102, 0.21, shirtMat, 22);
  abdomen.scale.set(1.18, 1.0, 0.72);
  abdomen.position.set(0, -0.07, 0);
  torsoGroup.add(abdomen);

  const chest = makeCapsuleMesh(0.145, 0.122, 0.22, shirtMat, 24);
  chest.scale.set(1.30, 1.0, 0.74);
  chest.position.set(0, 0.06, 0);
  torsoGroup.add(chest);

  const collar = new THREE.Mesh(
    new THREE.TorusGeometry(0.064, 0.015, 12, 24),
    shirtAccentMat
  );
  collar.rotation.x = Math.PI / 2;
  collar.position.set(0, 0.165, 0);
  torsoGroup.add(collar);

  // --- Neck bridge ---
  const neckMesh = makeCapsuleMesh(0.046, 0.054, 1.0, skinMat, 16);
  root.add(neckMesh);

  // --- Anatomical Head Group (Local +Z = face front, +Y = top) ---
  const headGroup = new THREE.Group();
  root.add(headGroup);

  const cranium = new THREE.Mesh(new THREE.SphereGeometry(0.095, 26, 22), skinMat);
  cranium.scale.set(0.86, 1.08, 0.96);
  cranium.castShadow = true;
  cranium.receiveShadow = true;
  headGroup.add(cranium);

  const jaw = new THREE.Mesh(new THREE.SphereGeometry(0.068, 20, 16), skinMat);
  jaw.position.set(0, -0.042, 0.016);
  jaw.scale.set(0.84, 0.85, 0.94);
  jaw.castShadow = true;
  headGroup.add(jaw);

  // Hair cap (crown + back + side temples)
  const hairCrown = new THREE.Mesh(
    new THREE.SphereGeometry(0.101, 24, 18, 0, Math.PI * 2, 0, Math.PI * 0.56),
    hairMat
  );
  hairCrown.position.set(0, 0.012, -0.012);
  hairCrown.scale.set(0.88, 1.04, 0.98);
  hairCrown.rotation.x = -0.22;
  hairCrown.castShadow = true;
  headGroup.add(hairCrown);

  const hairBack = new THREE.Mesh(new THREE.SphereGeometry(0.093, 18, 14), hairMat);
  hairBack.position.set(0, 0.005, -0.025);
  hairBack.scale.set(0.86, 0.96, 0.85);
  headGroup.add(hairBack);

  // Ears
  [-0.082, 0.082].forEach((xEar) => {
    const ear = new THREE.Mesh(new THREE.SphereGeometry(0.019, 10, 10), skinMat);
    ear.position.set(xEar, -0.008, -0.004);
    ear.scale.set(0.45, 1.05, 0.72);
    headGroup.add(ear);
  });

  // Nose, Eyes & Subtle Mouth
  const nose = makeCapsuleMesh(0.008, 0.013, 0.032, skinMat, 10);
  nose.position.set(0, -0.006, 0.089);
  nose.rotation.x = -0.25;
  headGroup.add(nose);

  [-0.03, 0.03].forEach((xEye) => {
    const eyeWhite = new THREE.Mesh(new THREE.SphereGeometry(0.011, 12, 10), scleraMat);
    eyeWhite.position.set(xEye, 0.016, 0.079);
    eyeWhite.scale.set(1.15, 0.78, 0.65);
    headGroup.add(eyeWhite);

    const iris = new THREE.Mesh(new THREE.SphereGeometry(0.0062, 10, 10), irisMat);
    iris.position.set(xEye, 0.016, 0.084);
    headGroup.add(iris);

    const brow = new THREE.Mesh(new THREE.BoxGeometry(0.025, 0.005, 0.008), hairMat);
    brow.position.set(xEye, 0.033, 0.081);
    headGroup.add(brow);
  });

  const mouth = new THREE.Mesh(new THREE.BoxGeometry(0.028, 0.006, 0.01), lipMat);
  mouth.position.set(0, -0.044, 0.079);
  headGroup.add(mouth);

  // --- Deltoids, Sleeves, Upper Arms, Elbows, Forearms, Hands ---
  const shoulderRight = new THREE.Mesh(new THREE.SphereGeometry(0.055, 16, 16), shirtMat);
  const shoulderLeft = new THREE.Mesh(new THREE.SphereGeometry(0.055, 16, 16), shirtMat);
  shoulderRight.castShadow = true;
  shoulderLeft.castShadow = true;
  root.add(shoulderRight, shoulderLeft);

  const createUpperArmGroup = () => {
    // Unit-Y group: 0..0.5 sleeve, 0.5..1.0 skin bicep
    const g = new THREE.Group();
    const sleeve = makeCapsuleMesh(0.049, 0.052, 0.48, shirtMat, 16);
    sleeve.position.y = -0.25;
    g.add(sleeve);

    const sleeveTrim = makeCapsuleMesh(0.046, 0.049, 0.04, shirtAccentMat, 16);
    sleeveTrim.position.y = -0.01;
    g.add(sleeveTrim);

    const armSkin = makeCapsuleMesh(0.036, 0.043, 0.52, skinMat, 16);
    armSkin.position.y = 0.25;
    g.add(armSkin);

    return g;
  };

  const upperArmRight = createUpperArmGroup();
  const upperArmLeft = createUpperArmGroup();
  root.add(upperArmRight, upperArmLeft);

  const elbowRight = new THREE.Mesh(new THREE.SphereGeometry(0.036, 14, 14), skinMat);
  const elbowLeft = new THREE.Mesh(new THREE.SphereGeometry(0.036, 14, 14), skinMat);
  elbowRight.castShadow = true;
  elbowLeft.castShadow = true;
  root.add(elbowRight, elbowLeft);

  const forearmRight = makeCapsuleMesh(0.028, 0.035, 1.0, skinMat, 16);
  const forearmLeft = makeCapsuleMesh(0.028, 0.035, 1.0, skinMat, 16);
  root.add(forearmRight, forearmLeft);

  const handRight = buildHandGroup(skinMat, palmShadeMat, -1);
  const handLeft = buildHandGroup(skinMat, palmShadeMat, 1);
  root.add(handRight, handLeft);

  // --- Optional X-Ray Kinematic Overlay (Off by default for movie look) ---
  const xrayJointMat = new THREE.MeshBasicMaterial({ color: 0xfbbf24 });
  const xrayLineMat = new THREE.LineBasicMaterial({
    color: 0x38bdf8,
    transparent: true,
    opacity: 0.7,
  });
  const xrayJointKeys = [
    "pelvis",
    "torso",
    "head",
    "right_shoulder",
    "right_elbow",
    "right_wrist",
    "left_shoulder",
    "left_elbow",
    "left_wrist",
  ];
  const xraySpheres: Record<string, THREE.Mesh> = {};
  xrayJointKeys.forEach((k) => {
    const m = new THREE.Mesh(new THREE.SphereGeometry(0.018, 10, 10), xrayJointMat);
    xrayGroup.add(m);
    xraySpheres[k] = m;
  });
  const gazeGeom = new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(),
    new THREE.Vector3(),
  ]);
  const gazeLine = new THREE.Line(gazeGeom, xrayLineMat);
  xrayGroup.add(gazeLine);

  const update = (
    keypoints: Record<string, [number, number, number]>,
    orientation: {
      yaw_rad: number;
      pitch_rad: number;
      gaze_x: number;
      gaze_y: number;
      gaze_z: number;
    },
    showXray: boolean
  ) => {
    xrayGroup.visible = showXray;

    const pelvis = toThree(keypoints.pelvis ?? [1.06, 0.0, 0.62]);
    const torso = toThree(keypoints.torso ?? [1.04, 0.0, 0.86]);
    const head = toThree(keypoints.head ?? [1.02, 0.0, 1.07]);
    const rSh = toThree(keypoints.right_shoulder ?? [1.04, 0.2, 0.87]);
    const rEl = toThree(keypoints.right_elbow ?? [0.94, 0.24, 0.72]);
    const rWr = toThree(keypoints.right_wrist ?? [0.82, 0.2, 0.68]);
    const lSh = toThree(keypoints.left_shoulder ?? [1.04, -0.2, 0.87]);
    const lEl = toThree(keypoints.left_elbow ?? [0.94, -0.24, 0.72]);
    const lWr = toThree(keypoints.left_wrist ?? [0.82, -0.2, 0.68]);

    // Grounded stool & pelvis
    lowerBodyGroup.position.copy(pelvis);

    // Gaze direction in Three.js world space
    const gazeDir = toThree([orientation.gaze_x, orientation.gaze_y, orientation.gaze_z]);
    if (gazeDir.lengthSq() < 1e-5) {
      gazeDir.set(-1, -0.2, 0);
    }
    gazeDir.normalize();

    // Torso sits cleanly between pelvis and neck base, rotated gently toward shoulder span & gaze
    const shoulderSpan = new THREE.Vector3().subVectors(lSh, rSh);
    const chestForward = new THREE.Vector3().crossVectors(UP, shoulderSpan).normalize();
    if (chestForward.dot(new THREE.Vector3(-1, 0, 0)) < 0) {
      chestForward.negate();
    }
    const torsoMid = new THREE.Vector3().lerpVectors(pelvis, torso, 0.65);
    torsoGroup.position.copy(torsoMid);
    const spineDir = new THREE.Vector3().subVectors(torso, pelvis).normalize();
    const chestHoriz = chestForward.clone().multiplyScalar(0.65).addScaledVector(
      new THREE.Vector3(gazeDir.x, 0, gazeDir.z).normalize(),
      0.35
    );
    torsoGroup.quaternion.copy(makeBasisQuaternion(chestHoriz.normalize(), spineDir));

    // Neck bridging upper torso collar to head
    const collarPos = torso.clone().add(new THREE.Vector3(0, 0.04, 0));
    orientBetweenY(neckMesh, collarPos, head.clone().add(new THREE.Vector3(0, -0.02, 0)));

    // Head looking along true human gaze
    headGroup.position.copy(head);
    headGroup.quaternion.copy(makeBasisQuaternion(gazeDir, UP));

    // Shoulders, upper arms, elbows, forearms
    shoulderRight.position.copy(rSh);
    shoulderLeft.position.copy(lSh);
    orientBetweenY(upperArmRight, rSh, rEl);
    orientBetweenY(upperArmLeft, lSh, lEl);
    elbowRight.position.copy(rEl);
    elbowLeft.position.copy(lEl);
    orientBetweenY(forearmRight, rEl, rWr);
    orientBetweenY(forearmLeft, lEl, lWr);

    // Hands aligned continuously with forearm extension
    const orientHand = (hand: THREE.Group, elbow: THREE.Vector3, wrist: THREE.Vector3) => {
      hand.position.copy(wrist);
      const foreDir = new THREE.Vector3().subVectors(wrist, elbow);
      if (foreDir.lengthSq() < 1e-6) foreDir.set(-1, -0.2, 0);
      foreDir.normalize();
      // +Y along forearm, +Z dorsal/up
      const colY = foreDir;
      let colX = new THREE.Vector3().crossVectors(colY, UP);
      if (colX.lengthSq() < 1e-5) colX = new THREE.Vector3(0, 0, 1);
      else colX.normalize();
      const colZ = new THREE.Vector3().crossVectors(colX, colY).normalize();
      hand.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(colX, colY, colZ));
    };
    orientHand(handRight, rEl, rWr);
    orientHand(handLeft, lEl, lWr);

    // Optional X-ray markers
    if (showXray) {
      xrayJointKeys.forEach((k) => {
        if (keypoints[k]) xraySpheres[k].position.copy(toThree(keypoints[k]));
      });
      gazeGeom.setFromPoints([head, head.clone().addScaledVector(gazeDir, 0.75)]);
    }
  };

  return { root, xrayGroup, update };
}
