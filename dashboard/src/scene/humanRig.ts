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

function orientSpanY(
  obj: THREE.Object3D,
  a: THREE.Vector3,
  b: THREE.Vector3,
  radiusScale = 1.0
): void {
  const diff = new THREE.Vector3().subVectors(b, a);
  const len = Math.max(diff.length(), 0.01);
  obj.position.copy(a).addScaledVector(diff, 0.5);
  obj.scale.set(radiusScale, len, radiusScale);
  obj.quaternion.setFromUnitVectors(UP, diff.normalize());
}

function makeCylinderMesh(
  radiusTop: number,
  radiusBot: number,
  height: number,
  mat: THREE.Material,
  radialSegs = 20
): THREE.Mesh {
  const mesh = new THREE.Mesh(
    new THREE.CylinderGeometry(radiusTop, radiusBot, height, radialSegs),
    mat
  );
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

function makeCapsule(
  radius: number,
  length: number,
  mat: THREE.Material
): THREE.Mesh {
  const mesh = new THREE.Mesh(new THREE.CapsuleGeometry(radius, length, 8, 18), mat);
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
  // Local +Y points away from wrist along hand reach, +Z points dorsal/up
  const g = new THREE.Group();

  const wristRound = new THREE.Mesh(new THREE.SphereGeometry(0.025, 14, 14), skinMat);
  wristRound.castShadow = true;
  g.add(wristRound);

  // Rounded anatomical palm
  const palm = new THREE.Mesh(new THREE.SphereGeometry(0.038, 18, 14), palmShadeMat);
  palm.scale.set(0.92, 1.05, 0.34);
  palm.position.set(0, 0.036, 0);
  palm.castShadow = true;
  palm.receiveShadow = true;
  g.add(palm);

  const fingerOffsets = [-0.021, -0.007, 0.008, 0.021];
  const fingerLengths = [0.038, 0.044, 0.041, 0.032];
  fingerOffsets.forEach((xOff, i) => {
    const fLen = fingerLengths[i];
    const finger = makeCapsule(0.0062, fLen, skinMat);
    finger.position.set(xOff, 0.072 + fLen * 0.42, -0.006);
    finger.rotation.x = -0.32;
    g.add(finger);
  });

  // Opposable thumb on medial edge
  const thumb = makeCapsule(0.0074, 0.028, skinMat);
  thumb.position.set(sideSign * 0.033, 0.035, -0.008);
  thumb.rotation.z = -sideSign * 0.62;
  thumb.rotation.x = -0.25;
  g.add(thumb);

  return g;
}

export function createRealisticHumanRig(): HumanRigHandles {
  const root = new THREE.Group();
  const xrayGroup = new THREE.Group();
  xrayGroup.visible = false;
  root.add(xrayGroup);

  // Natural warm human skin & workshop apparel materials
  const skinMat = new THREE.MeshPhysicalMaterial({
    color: 0xdda584,
    roughness: 0.56,
    metalness: 0.01,
    clearcoat: 0.06,
    clearcoatRoughness: 0.7,
    sheen: 0.25,
    sheenColor: new THREE.Color(0xf5cfb6),
  });
  const palmShadeMat = new THREE.MeshPhysicalMaterial({
    color: 0xd49976,
    roughness: 0.6,
    metalness: 0.01,
    sheen: 0.2,
    sheenColor: new THREE.Color(0xf0c1a5),
  });
  const hairMat = new THREE.MeshStandardMaterial({
    color: 0x1b1512,
    roughness: 0.88,
    metalness: 0.04,
  });
  const scleraMat = new THREE.MeshStandardMaterial({ color: 0xf8fafc, roughness: 0.2 });
  const irisMat = new THREE.MeshStandardMaterial({ color: 0x261d17, roughness: 0.25 });
  const lipMat = new THREE.MeshStandardMaterial({ color: 0xb67665, roughness: 0.58 });

  const shirtMat = new THREE.MeshStandardMaterial({
    color: 0x243244,
    roughness: 0.82,
    metalness: 0.04,
  });
  const shirtTrimMat = new THREE.MeshStandardMaterial({
    color: 0x334155,
    roughness: 0.76,
    metalness: 0.06,
  });
  const trouserMat = new THREE.MeshStandardMaterial({
    color: 0x181f2a,
    roughness: 0.86,
    metalness: 0.03,
  });
  const shoeMat = new THREE.MeshStandardMaterial({
    color: 0x0f141c,
    roughness: 0.7,
    metalness: 0.1,
  });
  const chairFrameMat = new THREE.MeshStandardMaterial({
    color: 0x1f2733,
    roughness: 0.45,
    metalness: 0.6,
  });
  const chairPadMat = new THREE.MeshStandardMaterial({
    color: 0x121822,
    roughness: 0.72,
    metalness: 0.08,
  });

  // --- Ergonomic Lab Chair & Seated Lower Body (Grounded at Floor y = 0) ---
  // Table spans x ∈ [0.02, 0.94], tabletop at y = 0.42 (underside y = 0.379).
  // Seat cushion & knees sit strictly at y <= 0.325 and x >= 0.96 to avoid table collision.
  const chairGroup = new THREE.Group();
  root.add(chairGroup);

  const seatCushion = makeCapsule(0.19, 0.02, chairPadMat);
  seatCushion.scale.set(1.0, 0.25, 1.05);
  seatCushion.position.set(0.0, 0.265, 0);
  chairGroup.add(seatCushion);

  const chairPost = makeCylinderMesh(0.024, 0.028, 0.24, chairFrameMat, 16);
  chairPost.position.set(0.0, 0.13, 0);
  chairGroup.add(chairPost);

  const chairFoot = makeCylinderMesh(0.07, 0.22, 0.025, chairFrameMat, 20);
  chairFoot.position.set(0.0, 0.013, 0);
  chairGroup.add(chairFoot);

  const backrestArm = makeCapsule(0.018, 0.32, chairFrameMat);
  backrestArm.position.set(0.16, 0.40, 0);
  backrestArm.rotation.z = -0.14;
  chairGroup.add(backrestArm);

  const backrestPad = makeCapsule(0.06, 0.18, chairPadMat);
  backrestPad.scale.set(0.55, 1.0, 2.2);
  backrestPad.position.set(0.17, 0.55, 0);
  chairGroup.add(backrestPad);

  // Seated hips & legs mounted directly on seat cushion (y = 0.29, completely clear of 0.42m tabletop)
  const hipsMesh = new THREE.Mesh(new THREE.SphereGeometry(0.12, 20, 16), trouserMat);
  hipsMesh.scale.set(0.95, 0.65, 1.25);
  hipsMesh.position.set(-0.02, 0.305, 0);
  hipsMesh.castShadow = true;
  chairGroup.add(hipsMesh);

  [-0.095, 0.095].forEach((zOff) => {
    // Thigh stays strictly under y = 0.34 and behind/outside tabletop surface
    const thigh = makeCapsule(0.052, 0.20, trouserMat);
    thigh.position.set(-0.11, 0.285, zOff);
    thigh.rotation.z = Math.PI / 2 - 0.12;
    chairGroup.add(thigh);

    // Knee & calf descend cleanly to studio floor outside table back edge (x ≈ 0.95)
    const shin = makeCapsule(0.042, 0.20, trouserMat);
    shin.position.set(-0.22, 0.155, zOff);
    shin.rotation.z = -0.04;
    chairGroup.add(shin);

    const shoe = makeCapsule(0.035, 0.085, shoeMat);
    shoe.scale.set(1.0, 0.85, 0.88);
    shoe.position.set(-0.26, 0.028, zOff);
    shoe.rotation.z = Math.PI / 2;
    chairGroup.add(shoe);
  });

  // Lower lumbar bridge connecting seated hips (y=0.35) seamlessly up to chest/torso (y=0.86)
  const lumbarBridge = makeCylinderMesh(0.105, 0.125, 1.0, shirtMat, 22);
  root.add(lumbarBridge);

  // --- Organic Contoured Upper Torso (Zero Flat Cylinder Caps) ---
  const torsoGroup = new THREE.Group();
  root.add(torsoGroup);

  const upperChest = new THREE.Mesh(new THREE.SphereGeometry(0.148, 26, 20), shirtMat);
  upperChest.scale.set(1.22, 1.15, 0.72);
  upperChest.castShadow = true;
  upperChest.receiveShadow = true;
  torsoGroup.add(upperChest);

  const collarRing = new THREE.Mesh(
    new THREE.TorusGeometry(0.062, 0.016, 12, 24),
    shirtTrimMat
  );
  collarRing.rotation.x = Math.PI / 2;
  collarRing.position.set(0, 0.142, 0);
  torsoGroup.add(collarRing);

  // Smooth collarbone / trapezius bridges connecting torso collar to each shoulder joint
  const trapRight = makeCylinderMesh(0.048, 0.062, 1.0, shirtMat, 16);
  const trapLeft = makeCylinderMesh(0.048, 0.062, 1.0, shirtMat, 16);
  root.add(trapRight, trapLeft);

  // --- Neck Bridge ---
  const neckMesh = makeCylinderMesh(0.044, 0.052, 1.0, skinMat, 16);
  root.add(neckMesh);

  // --- Anatomical Head Group (Local +Z = face front, +Y = head top) ---
  const headGroup = new THREE.Group();
  root.add(headGroup);

  const cranium = new THREE.Mesh(new THREE.SphereGeometry(0.092, 26, 22), skinMat);
  cranium.scale.set(0.84, 1.06, 0.96);
  cranium.castShadow = true;
  cranium.receiveShadow = true;
  headGroup.add(cranium);

  const jaw = new THREE.Mesh(new THREE.SphereGeometry(0.064, 20, 16), skinMat);
  jaw.position.set(0, -0.04, 0.014);
  jaw.scale.set(0.82, 0.84, 0.92);
  jaw.castShadow = true;
  headGroup.add(jaw);

  // Hair cap cleanly seated over crown & nape
  const hairCrown = new THREE.Mesh(
    new THREE.SphereGeometry(0.097, 24, 18, 0, Math.PI * 2, 0, Math.PI * 0.56),
    hairMat
  );
  hairCrown.position.set(0, 0.012, -0.01);
  hairCrown.scale.set(0.86, 1.02, 0.98);
  hairCrown.rotation.x = -0.22;
  hairCrown.castShadow = true;
  headGroup.add(hairCrown);

  const hairBack = new THREE.Mesh(new THREE.SphereGeometry(0.088, 18, 14), hairMat);
  hairBack.position.set(0, 0.005, -0.022);
  hairBack.scale.set(0.84, 0.92, 0.82);
  headGroup.add(hairBack);

  [-0.079, 0.079].forEach((xEar) => {
    const ear = new THREE.Mesh(new THREE.SphereGeometry(0.018, 10, 10), skinMat);
    ear.position.set(xEar, -0.006, -0.004);
    ear.scale.set(0.45, 1.05, 0.72);
    headGroup.add(ear);
  });

  const nose = makeCapsule(0.0085, 0.022, skinMat);
  nose.position.set(0, -0.005, 0.087);
  nose.rotation.x = -0.22;
  headGroup.add(nose);

  [-0.029, 0.029].forEach((xEye) => {
    const eyeWhite = new THREE.Mesh(new THREE.SphereGeometry(0.01, 12, 10), scleraMat);
    eyeWhite.position.set(xEye, 0.016, 0.078);
    eyeWhite.scale.set(1.15, 0.76, 0.62);
    headGroup.add(eyeWhite);

    const iris = new THREE.Mesh(new THREE.SphereGeometry(0.0058, 10, 10), irisMat);
    iris.position.set(xEye, 0.016, 0.082);
    headGroup.add(iris);

    const brow = new THREE.Mesh(new THREE.BoxGeometry(0.024, 0.0045, 0.007), hairMat);
    brow.position.set(xEye, 0.032, 0.08);
    headGroup.add(brow);
  });

  const mouth = new THREE.Mesh(new THREE.BoxGeometry(0.026, 0.0055, 0.008), lipMat);
  mouth.position.set(0, -0.042, 0.076);
  headGroup.add(mouth);

  // --- Articulated Shoulders, Sleeves, Upper Arms, Elbows, Forearms, Hands ---
  const shoulderRight = new THREE.Mesh(new THREE.SphereGeometry(0.056, 18, 16), shirtMat);
  const shoulderLeft = new THREE.Mesh(new THREE.SphereGeometry(0.056, 18, 16), shirtMat);
  shoulderRight.castShadow = true;
  shoulderLeft.castShadow = true;
  root.add(shoulderRight, shoulderLeft);

  const createUpperArmGroup = () => {
    const g = new THREE.Group();
    const sleeve = makeCylinderMesh(0.049, 0.054, 0.44, shirtMat, 18);
    sleeve.position.y = -0.26;
    g.add(sleeve);

    const sleeveCuff = makeCylinderMesh(0.05, 0.05, 0.045, shirtTrimMat, 18);
    sleeveCuff.position.y = -0.03;
    g.add(sleeveCuff);

    const armSkin = makeCylinderMesh(0.036, 0.044, 0.56, skinMat, 18);
    armSkin.position.y = 0.22;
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

  const forearmRight = makeCylinderMesh(0.027, 0.035, 1.0, skinMat, 16);
  const forearmLeft = makeCylinderMesh(0.027, 0.035, 1.0, skinMat, 16);
  root.add(forearmRight, forearmLeft);

  const handRight = buildHandGroup(skinMat, palmShadeMat, -1);
  const handLeft = buildHandGroup(skinMat, palmShadeMat, 1);
  root.add(handRight, handLeft);

  // --- Optional X-Ray Kinematic Overlay ---
  const xrayJointMat = new THREE.MeshBasicMaterial({
    color: 0xfbbf24,
    depthTest: false,
    transparent: true,
    opacity: 0.92,
  });
  const xrayLineMat = new THREE.LineBasicMaterial({
    color: 0x38bdf8,
    transparent: true,
    opacity: 0.85,
    depthTest: false,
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
    m.renderOrder = 20;
    xrayGroup.add(m);
    xraySpheres[k] = m;
  });
  const gazeGeom = new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(),
    new THREE.Vector3(),
  ]);
  const gazeLine = new THREE.Line(gazeGeom, xrayLineMat);
  gazeLine.renderOrder = 20;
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

    // Grounded seat behind table edge (table back edge at x = 0.94; seat centered at x >= 1.16)
    const seatX = Math.max(pelvis.x + 0.11, 1.16);
    chairGroup.position.set(seatX, 0.0, pelvis.z);

    // Gaze direction in Three.js world space
    const gazeDir = toThree([orientation.gaze_x, orientation.gaze_y, orientation.gaze_z]);
    if (gazeDir.lengthSq() < 1e-5) {
      gazeDir.set(-1, -0.25, 0);
    }
    gazeDir.normalize();

    // Chest orientation smoothly tracks shoulders & gaze horizontal facing
    const shoulderSpan = new THREE.Vector3().subVectors(lSh, rSh);
    const chestForward = new THREE.Vector3().crossVectors(UP, shoulderSpan).normalize();
    if (chestForward.dot(new THREE.Vector3(-1, 0, 0)) < 0) {
      chestForward.negate();
    }
    const gazeHoriz = new THREE.Vector3(gazeDir.x, 0, gazeDir.z);
    if (gazeHoriz.lengthSq() > 1e-5) gazeHoriz.normalize();
    else gazeHoriz.set(-1, 0, 0);

    const chestHoriz = chestForward.clone().multiplyScalar(0.65).addScaledVector(gazeHoriz, 0.35);
    const hipOrigin = new THREE.Vector3(seatX - 0.02, 0.325, pelvis.z);
    const chestCenter = torso.clone().add(new THREE.Vector3(0, -0.04, 0));
    const spineDir = new THREE.Vector3().subVectors(torso, pelvis).normalize();

    // Smooth lumbar/waist connecting seated hips to upper chest
    orientSpanY(lumbarBridge, hipOrigin, chestCenter, 1.0);
    lumbarBridge.scale.set(0.88, lumbarBridge.scale.y, 1.12);

    torsoGroup.position.copy(chestCenter);
    torsoGroup.quaternion.copy(makeBasisQuaternion(chestHoriz.normalize(), spineDir));

    // Shoulder trapezius bridges
    const collarCenter = torso.clone().add(new THREE.Vector3(0, 0.06, 0));
    orientSpanY(trapRight, collarCenter, rSh);
    orientSpanY(trapLeft, collarCenter, lSh);

    // Neck & Head (clamp downward gaze pitch subtly for natural posture)
    orientSpanY(neckMesh, torso.clone().add(new THREE.Vector3(0, 0.04, 0)), head);
    const naturalHeadForward = gazeDir.clone();
    naturalHeadForward.y = Math.max(-0.55, Math.min(0.35, naturalHeadForward.y));
    headGroup.position.copy(head);
    headGroup.quaternion.copy(makeBasisQuaternion(naturalHeadForward.normalize(), UP));

    // Shoulders, upper arms, elbows, forearms
    shoulderRight.position.copy(rSh);
    shoulderLeft.position.copy(lSh);
    orientSpanY(upperArmRight, rSh, rEl);
    orientSpanY(upperArmLeft, lSh, lEl);
    elbowRight.position.copy(rEl);
    elbowLeft.position.copy(lEl);
    orientSpanY(forearmRight, rEl, rWr);
    orientSpanY(forearmLeft, lEl, lWr);

    // Hands aligned along forearm reach vector
    const orientHand = (hand: THREE.Group, elbow: THREE.Vector3, wrist: THREE.Vector3) => {
      hand.position.copy(wrist);
      const foreDir = new THREE.Vector3().subVectors(wrist, elbow);
      if (foreDir.lengthSq() < 1e-6) foreDir.set(-1, -0.2, 0);
      foreDir.normalize();
      const colY = foreDir;
      let colX = new THREE.Vector3().crossVectors(colY, UP);
      if (colX.lengthSq() < 1e-5) colX = new THREE.Vector3(0, 0, 1);
      else colX.normalize();
      const colZ = new THREE.Vector3().crossVectors(colX, colY).normalize();
      hand.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(colX, colY, colZ));
    };
    orientHand(handRight, rEl, rWr);
    orientHand(handLeft, lEl, lWr);

    if (showXray) {
      xrayJointKeys.forEach((k) => {
        if (keypoints[k]) xraySpheres[k].position.copy(toThree(keypoints[k]));
      });
      const eyeStart = head.clone().addScaledVector(gazeDir, 0.085);
      gazeGeom.setFromPoints([eyeStart, eyeStart.clone().addScaledVector(gazeDir, 0.72)]);
    }
  };

  return { root, xrayGroup, update };
}
