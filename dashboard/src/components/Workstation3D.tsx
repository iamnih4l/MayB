import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { Camera, Eye, EyeOff, Layers } from "lucide-react";
import { createRealisticHumanRig } from "@/scene/humanRig";
import { TelemetryFrame } from "@/types/mayb";

type CameraPreset = "director" | "human" | "workbench" | "robot";

interface Workstation3DProps {
  frame: TelemetryFrame | null;
  cinemaMode?: boolean;
  webcamActive?: boolean;
}

const CAMERA_PRESETS: Record<
  CameraPreset,
  { label: string; theta: number; phi: number; radius: number; target: [number, number, number] }
> = {
  director: { label: "Director", theta: 0.78, phi: 1.06, radius: 2.08, target: [0.54, 0.60, 0.0] },
  human: { label: "Collaborator POV", theta: -0.42, phi: 1.06, radius: 1.48, target: [0.46, 0.56, 0.0] },
  workbench: { label: "Top-Down", theta: 1.57, phi: 0.28, radius: 1.65, target: [0.5, 0.45, 0.0] },
  robot: { label: "Panda Focus", theta: 2.35, phi: 0.98, radius: 1.42, target: [0.22, 0.66, 0.0] },
};

function toThree(pos: [number, number, number]): THREE.Vector3 {
  return new THREE.Vector3(pos[0], pos[2], -pos[1]);
}

function updateCylinderBetween(
  mesh: THREE.Mesh,
  a: THREE.Vector3,
  b: THREE.Vector3,
  radiusScale = 1.0
) {
  const diff = new THREE.Vector3().subVectors(b, a);
  const len = Math.max(diff.length(), 0.01);
  mesh.position.copy(a).addScaledVector(diff, 0.5);
  mesh.scale.set(radiusScale, len, radiusScale);
  mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), diff.normalize());
}

export const Workstation3D: React.FC<Workstation3DProps> = ({
  frame,
  cinemaMode = true,
  webcamActive = false,
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const frameRef = useRef<TelemetryFrame | null>(frame);
  frameRef.current = frame;

  const [preset, setPreset] = useState<CameraPreset>("director");
  const [showHud, setShowHud] = useState(true);
  const [showXray, setShowXray] = useState(false);
  const [webcamPreviewUrl, setWebcamPreviewUrl] = useState<string | null>(null);

  const showXrayRef = useRef(showXray);
  showXrayRef.current = showXray;

  const isWebcamLive = webcamActive || frame?.human?.source === "webcam";
  useEffect(() => {
    if (!isWebcamLive) {
      setWebcamPreviewUrl((prev) => {
        if (prev) URL.revokeObjectURL(prev);
        return null;
      });
      return;
    }
    let cancelled = false;
    let activeUrl: string | null = null;
    const pollPreview = async () => {
      try {
        const res = await fetch("/api/webcam/preview", { cache: "no-store" });
        if (!cancelled && res.status === 200) {
          const blob = await res.blob();
          const nextUrl = URL.createObjectURL(blob);
          if (activeUrl) URL.revokeObjectURL(activeUrl);
          activeUrl = nextUrl;
          setWebcamPreviewUrl(nextUrl);
        }
      } catch {
        // Ignore transient poll error
      }
    };
    void pollPreview();
    const timer = window.setInterval(() => {
      void pollPreview();
    }, 110);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
      if (activeUrl) URL.revokeObjectURL(activeUrl);
    };
  }, [isWebcamLive]);

  const camDesiredRef = useRef({
    theta: CAMERA_PRESETS.director.theta,
    phi: CAMERA_PRESETS.director.phi,
    radius: CAMERA_PRESETS.director.radius,
    target: new THREE.Vector3(...CAMERA_PRESETS.director.target),
  });

  const selectPreset = (p: CameraPreset) => {
    setPreset(p);
    const cfg = CAMERA_PRESETS[p];
    camDesiredRef.current.theta = cfg.theta;
    camDesiredRef.current.phi = cfg.phi;
    camDesiredRef.current.radius = cfg.radius;
    camDesiredRef.current.target.set(...cfg.target);
  };

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x07090e);
    scene.fog = new THREE.FogExp2(0x07090e, 0.095);

    const camera = new THREE.PerspectiveCamera(
      40,
      Math.max(container.clientWidth, 300) / Math.max(container.clientHeight, 240),
      0.04,
      24
    );

    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.12;
    container.appendChild(renderer.domElement);

    // Smooth camera state
    let theta = camDesiredRef.current.theta;
    let phi = camDesiredRef.current.phi;
    let radius = camDesiredRef.current.radius;
    const lookTarget = camDesiredRef.current.target.clone();
    let dragging = false;
    let prevX = 0;
    let prevY = 0;

    const onDown = (e: MouseEvent) => {
      dragging = true;
      prevX = e.clientX;
      prevY = e.clientY;
    };
    const onMove = (e: MouseEvent) => {
      if (!dragging) return;
      camDesiredRef.current.theta -= (e.clientX - prevX) * 0.0075;
      camDesiredRef.current.phi = Math.max(
        0.22,
        Math.min(1.48, camDesiredRef.current.phi - (e.clientY - prevY) * 0.0075)
      );
      prevX = e.clientX;
      prevY = e.clientY;
    };
    const onUp = () => {
      dragging = false;
    };
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      camDesiredRef.current.radius = Math.max(
        0.85,
        Math.min(3.6, camDesiredRef.current.radius + e.deltaY * 0.0012)
      );
    };

    const dom = renderer.domElement;
    dom.addEventListener("mousedown", onDown);
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    dom.addEventListener("wheel", onWheel, { passive: false });

    // Cinematic 3-point + hemisphere studio lighting
    scene.add(new THREE.HemisphereLight(0xdbeafe, 0x0f172a, 0.72));

    const keyLight = new THREE.DirectionalLight(0xfff7ed, 1.75);
    keyLight.position.set(1.8, 3.1, 1.5);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(2048, 2048);
    keyLight.shadow.camera.near = 0.5;
    keyLight.shadow.camera.far = 7.5;
    keyLight.shadow.camera.left = -1.5;
    keyLight.shadow.camera.right = 1.5;
    keyLight.shadow.camera.top = 1.5;
    keyLight.shadow.camera.bottom = -1.5;
    keyLight.shadow.bias = -0.0005;
    scene.add(keyLight);

    const coolRimLight = new THREE.DirectionalLight(0x38bdf8, 0.55);
    coolRimLight.position.set(-1.6, 1.8, -1.4);
    scene.add(coolRimLight);

    const warmHumanFill = new THREE.PointLight(0xffedd5, 0.45, 2.5);
    warmHumanFill.position.set(0.75, 1.35, -0.35);
    scene.add(warmHumanFill);

    // Studio floor & subtle radial grid
    const floorMat = new THREE.MeshStandardMaterial({
      color: 0x090c12,
      roughness: 0.85,
      metalness: 0.15,
    });
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(14, 14), floorMat);
    floor.rotation.x = -Math.PI / 2;
    floor.receiveShadow = true;
    scene.add(floor);

    const grid = new THREE.GridHelper(6, 30, 0x1e293b, 0x111827);
    grid.position.y = 0.002;
    scene.add(grid);

    // Collaborative Workbench with dark slate surface, steel trim & legs
    const tableGroup = new THREE.Group();
    const tableTopMat = new THREE.MeshStandardMaterial({
      color: 0x161c26,
      roughness: 0.58,
      metalness: 0.18,
    });
    const tableTrimMat = new THREE.MeshStandardMaterial({
      color: 0x263142,
      roughness: 0.42,
      metalness: 0.52,
    });
    const tableSlab = new THREE.Mesh(new THREE.BoxGeometry(0.92, 0.036, 1.16), tableTopMat);
    tableSlab.position.set(0.48, 0.402, 0);
    tableSlab.castShadow = true;
    tableSlab.receiveShadow = true;
    tableGroup.add(tableSlab);

    const tableApron = new THREE.Mesh(new THREE.BoxGeometry(0.86, 0.022, 1.10), tableTrimMat);
    tableApron.position.set(0.48, 0.376, 0);
    tableGroup.add(tableApron);

    const legGeo = new THREE.CylinderGeometry(0.024, 0.022, 0.38, 14);
    [
      [0.06, -0.52],
      [0.9, -0.52],
      [0.06, 0.52],
      [0.9, 0.52],
    ].forEach(([lx, lz]) => {
      const leg = new THREE.Mesh(legGeo, tableTrimMat);
      leg.position.set(lx, 0.19, lz);
      leg.castShadow = true;
      leg.receiveShadow = true;
      tableGroup.add(leg);
    });
    scene.add(tableGroup);

    // Handover Zone luminous pad + outer ring
    const handoverGroup = new THREE.Group();
    handoverGroup.position.set(0.48, 0.422, 0.0);
    const handoverRing = new THREE.Mesh(
      new THREE.RingGeometry(0.068, 0.084, 40),
      new THREE.MeshBasicMaterial({
        color: 0x10b981,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.72,
      })
    );
    handoverRing.rotation.x = -Math.PI / 2;
    const handoverFill = new THREE.Mesh(
      new THREE.CircleGeometry(0.068, 40),
      new THREE.MeshBasicMaterial({
        color: 0x10b981,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.12,
      })
    );
    handoverFill.rotation.x = -Math.PI / 2;
    handoverGroup.add(handoverRing, handoverFill);
    scene.add(handoverGroup);

    // Predicted target highlight beacon (animated softly above target object)
    const targetBeaconGroup = new THREE.Group();
    targetBeaconGroup.visible = false;
    const targetRingMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.9,
    });
    const targetHighlight = new THREE.Mesh(new THREE.RingGeometry(0.044, 0.056, 36), targetRingMat);
    targetHighlight.rotation.x = -Math.PI / 2;
    const targetAura = new THREE.Mesh(
      new THREE.CylinderGeometry(0.044, 0.044, 0.09, 32, 1, true),
      new THREE.MeshBasicMaterial({
        color: 0x38bdf8,
        transparent: true,
        opacity: 0.14,
        side: THREE.DoubleSide,
      })
    );
    targetAura.position.y = 0.045;
    targetBeaconGroup.add(targetHighlight, targetAura);
    scene.add(targetBeaconGroup);

    // --- Franka Emika Panda 7-DOF Articulated Manipulator ---
    const pedestal = new THREE.Mesh(
      new THREE.CylinderGeometry(0.092, 0.112, 0.055, 28),
      new THREE.MeshStandardMaterial({ color: 0x1f2937, metalness: 0.6, roughness: 0.35 })
    );
    pedestal.position.set(0.0, 0.448, 0.0);
    pedestal.castShadow = true;
    pedestal.receiveShadow = true;
    scene.add(pedestal);

    const statusHaloMat = new THREE.MeshBasicMaterial({
      color: 0x10b981,
      transparent: true,
      opacity: 0.85,
      side: THREE.DoubleSide,
    });
    const statusHalo = new THREE.Mesh(new THREE.RingGeometry(0.105, 0.122, 40), statusHaloMat);
    statusHalo.rotation.x = -Math.PI / 2;
    statusHalo.position.set(0.0, 0.423, 0.0);
    scene.add(statusHalo);

    const robotLinkMat = new THREE.MeshPhysicalMaterial({
      color: 0xf1f5f9,
      metalness: 0.18,
      roughness: 0.28,
      clearcoat: 0.3,
    });
    const robotJointMat = new THREE.MeshStandardMaterial({
      color: 0x1e293b,
      metalness: 0.65,
      roughness: 0.32,
    });
    const linkNames = ["link1", "link2", "link3", "link4", "link5", "link6", "link7", "hand"];
    const robotJointSpheres = linkNames.map((_, idx) => {
      const r = idx === linkNames.length - 1 ? 0.028 : 0.04 - idx * 0.0015;
      const m = new THREE.Mesh(new THREE.SphereGeometry(r, 18, 18), robotJointMat);
      m.castShadow = true;
      m.receiveShadow = true;
      scene.add(m);
      return m;
    });
    const robotSegments = Array.from({ length: linkNames.length }, (_, idx) => {
      const rTop = idx === linkNames.length - 1 ? 0.022 : 0.032 - idx * 0.0012;
      const rBot = idx === linkNames.length - 1 ? 0.026 : 0.035 - idx * 0.0012;
      const m = new THREE.Mesh(new THREE.CylinderGeometry(rTop, rBot, 1.0, 18), robotLinkMat);
      m.castShadow = true;
      m.receiveShadow = true;
      scene.add(m);
      return m;
    });

    // Gripper housing & fingers (mechanically connected from hand flange to ee_tcp)
    const handHousing = new THREE.Mesh(
      new THREE.CylinderGeometry(0.026, 0.022, 1.0, 16),
      robotLinkMat
    );
    handHousing.castShadow = true;
    scene.add(handHousing);

    const gripperRail = new THREE.Mesh(
      new THREE.BoxGeometry(0.026, 0.024, 0.095),
      robotJointMat
    );
    gripperRail.castShadow = true;
    scene.add(gripperRail);

    const fingerMat = new THREE.MeshStandardMaterial({
      color: 0x94a3b8,
      metalness: 0.72,
      roughness: 0.25,
    });
    const fingerTipMat = new THREE.MeshStandardMaterial({ color: 0x0f172a, roughness: 0.8 });
    const buildFinger = () => {
      const g = new THREE.Group();
      const body = new THREE.Mesh(new THREE.BoxGeometry(0.013, 0.052, 0.012), fingerMat);
      body.castShadow = true;
      const pad = new THREE.Mesh(new THREE.BoxGeometry(0.011, 0.018, 0.006), fingerTipMat);
      pad.position.set(0, -0.019, 0);
      g.add(body, pad);
      return g;
    };
    const fingerLeft = buildFinger();
    const fingerRight = buildFinger();
    scene.add(fingerLeft, fingerRight);

    // --- Interactive Workstation Objects ---
    const redGroup = new THREE.Group();
    const redBody = new THREE.Mesh(
      new THREE.BoxGeometry(0.042, 0.052, 0.042),
      new THREE.MeshPhysicalMaterial({ color: 0xef4444, roughness: 0.28, clearcoat: 0.2 })
    );
    redBody.castShadow = true;
    redBody.receiveShadow = true;
    const redCap = new THREE.Mesh(
      new THREE.CylinderGeometry(0.012, 0.012, 0.012, 16),
      new THREE.MeshStandardMaterial({ color: 0xfca5a5, roughness: 0.3 })
    );
    redCap.position.y = 0.028;
    redGroup.add(redBody, redCap);

    const blueGroup = new THREE.Group();
    const blueBody = new THREE.Mesh(
      new THREE.BoxGeometry(0.042, 0.052, 0.042),
      new THREE.MeshPhysicalMaterial({ color: 0x3b82f6, roughness: 0.28, clearcoat: 0.2 })
    );
    blueBody.castShadow = true;
    blueBody.receiveShadow = true;
    const blueCap = new THREE.Mesh(
      new THREE.CylinderGeometry(0.012, 0.012, 0.012, 16),
      new THREE.MeshStandardMaterial({ color: 0x93c5fd, roughness: 0.3 })
    );
    blueCap.position.y = 0.028;
    blueGroup.add(blueBody, blueCap);

    // Realistic two-part Screwdriver (amber grip + steel shaft)
    const screwdriverGroup = new THREE.Group();
    const sdHandle = new THREE.Mesh(
      new THREE.CylinderGeometry(0.016, 0.018, 0.095, 16),
      new THREE.MeshPhysicalMaterial({ color: 0xf59e0b, roughness: 0.32, clearcoat: 0.3 })
    );
    sdHandle.rotation.x = Math.PI / 2;
    sdHandle.castShadow = true;
    const sdCollar = new THREE.Mesh(
      new THREE.CylinderGeometry(0.014, 0.014, 0.014, 16),
      new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.5 })
    );
    sdCollar.rotation.x = Math.PI / 2;
    sdCollar.position.z = 0.05;
    const sdShaft = new THREE.Mesh(
      new THREE.CylinderGeometry(0.0045, 0.0045, 0.09, 12),
      new THREE.MeshStandardMaterial({ color: 0xcbd5e1, metalness: 0.85, roughness: 0.2 })
    );
    sdShaft.rotation.x = Math.PI / 2;
    sdShaft.position.z = 0.095;
    sdShaft.castShadow = true;
    screwdriverGroup.add(sdHandle, sdCollar, sdShaft);

    const containerGroup = new THREE.Group();
    const tray = new THREE.Mesh(
      new THREE.BoxGeometry(0.14, 0.044, 0.18),
      new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.65, metalness: 0.2 })
    );
    tray.castShadow = true;
    tray.receiveShadow = true;
    containerGroup.add(tray);

    const platformGroup = new THREE.Group();
    const platBase = new THREE.Mesh(
      new THREE.BoxGeometry(0.18, 0.028, 0.22),
      new THREE.MeshStandardMaterial({ color: 0x0f514c, roughness: 0.5, metalness: 0.25 })
    );
    platBase.castShadow = true;
    platBase.receiveShadow = true;
    const platTrim = new THREE.Mesh(
      new THREE.BoxGeometry(0.184, 0.005, 0.224),
      new THREE.MeshStandardMaterial({ color: 0x14b8a6, roughness: 0.4, metalness: 0.3 })
    );
    platTrim.position.y = 0.014;
    platformGroup.add(platBase, platTrim);

    const objGroups: Record<string, THREE.Object3D> = {
      red_component: redGroup,
      blue_component: blueGroup,
      screwdriver: screwdriverGroup,
      tool_container: containerGroup,
      assembly_platform: platformGroup,
    };
    Object.values(objGroups).forEach((g) => scene.add(g));

    // --- Realistic Skin-Tone Anatomical Human Rig ---
    const humanRig = createRealisticHumanRig();
    scene.add(humanRig.root);

    // Subtle right wrist motion trail (shown only when X-Ray overlay enabled)
    const trailPoints: THREE.Vector3[] = [];
    const trailGeom = new THREE.BufferGeometry();
    const trailLine = new THREE.Line(
      trailGeom,
      new THREE.LineBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.65 })
    );
    scene.add(trailLine);

    const clock = new THREE.Clock();
    let animId = 0;

    const renderLoop = () => {
      animId = requestAnimationFrame(renderLoop);
      const t = clock.getElapsedTime();

      // Smoothly ease camera toward target preset / drag target
      const d = camDesiredRef.current;
      theta += (d.theta - theta) * 0.14;
      phi += (d.phi - phi) * 0.14;
      radius += (d.radius - radius) * 0.14;
      lookTarget.lerp(d.target, 0.14);

      camera.position.set(
        lookTarget.x + radius * Math.sin(phi) * Math.cos(theta),
        lookTarget.y + radius * Math.cos(phi),
        lookTarget.z + radius * Math.sin(phi) * Math.sin(theta)
      );
      camera.lookAt(lookTarget);

      const cur = frameRef.current;
      if (cur) {
        // Robot link positions
        const basePt = new THREE.Vector3(0, 0.42, 0);
        const lpos = cur.scene.joint_link_positions || {};
        let prevPt = basePt;
        linkNames.forEach((name, idx) => {
          const raw = lpos[name];
          if (raw) {
            const p = toThree(raw);
            robotJointSpheres[idx].position.copy(p);
            updateCylinderBetween(robotSegments[idx], prevPt, p);
            prevPt = p;
          }
        });

        // Connected Gripper housing & opening
        const eeP = toThree(cur.scene.ee_pose.position);
        const handRaw = lpos.hand;
        const handP = handRaw ? toThree(handRaw) : eeP.clone().add(new THREE.Vector3(0, 0.1, 0));
        const wristDir = new THREE.Vector3().subVectors(eeP, handP);
        if (wristDir.lengthSq() < 1e-6) wristDir.set(0, -1, 0);
        wristDir.normalize();

        const railPos = eeP.clone().addScaledVector(wristDir, -0.042);
        updateCylinderBetween(handHousing, handP, railPos);

        const quat = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, -1, 0), wristDir);
        gripperRail.position.copy(railPos);
        gripperRail.quaternion.copy(quat);

        const lateral = new THREE.Vector3(0, 0, 1).applyQuaternion(quat);
        const halfOpen = Math.max(0.01, cur.scene.gripper_opening * 0.5);
        const fingerCenter = eeP.clone().addScaledVector(wristDir, -0.015);
        fingerLeft.position.copy(fingerCenter).addScaledVector(lateral, -halfOpen);
        fingerRight.position.copy(fingerCenter).addScaledVector(lateral, halfOpen);
        fingerLeft.quaternion.copy(quat);
        fingerRight.quaternion.copy(quat);

        // Status Halo color reflecting live safety / decision state
        const safety = cur.decision?.safety_status;
        if (safety?.estop_active || safety?.is_safe === false) {
          statusHaloMat.color.setHex(0xf43f5e);
        } else if (safety && safety.speed_scale < 1.0) {
          statusHaloMat.color.setHex(0xf59e0b);
        } else if (
          cur.decision?.decision === "retrieve_component" ||
          cur.decision?.decision === "prepare_handover"
        ) {
          statusHaloMat.color.setHex(0x38bdf8);
        } else {
          statusHaloMat.color.setHex(0x10b981);
        }

        // Objects
        Object.entries(cur.scene.objects).forEach(([name, obj]) => {
          const g = objGroups[name];
          if (g) {
            g.position.copy(toThree(obj.position));
          }
        });

        // Target highlight beacon with subtle gentle pulse (green when fist-locked, sky when aiming/predicting)
        const lockedTarget = cur.human.locked_target;
        const aimTarget = cur.human.source === "webcam" ? cur.human.aim_target : undefined;
        const predTarget = cur.prediction?.target_object;
        const highlightKey =
          lockedTarget && lockedTarget !== "none"
            ? lockedTarget
            : aimTarget && aimTarget !== "none"
              ? aimTarget
              : predTarget;

        if (highlightKey && highlightKey !== "none" && cur.scene.objects[highlightKey]) {
          const tp = toThree(cur.scene.objects[highlightKey].position);
          targetBeaconGroup.position.set(tp.x, 0.425, tp.z);
          const pulse = 1.0 + (lockedTarget ? 0.12 : 0.08) * Math.sin(t * 5.0);
          targetHighlight.scale.set(pulse, pulse, 1);
          targetRingMat.color.setHex(lockedTarget ? 0x10b981 : 0x38bdf8);
          (targetAura.material as THREE.MeshBasicMaterial).color.setHex(
            lockedTarget ? 0x10b981 : 0x38bdf8
          );
          targetBeaconGroup.visible = true;
        } else {
          targetBeaconGroup.visible = false;
        }

        // Realistic articulated human update
        humanRig.update(
          cur.human.keypoints,
          cur.human.body_orientation,
          showXrayRef.current
        );

        // Optional hand motion ribbon
        trailLine.visible = showXrayRef.current;
        if (cur.human.keypoints.right_wrist) {
          const rw3 = toThree(cur.human.keypoints.right_wrist);
          const last = trailPoints[trailPoints.length - 1];
          if (!last || last.distanceTo(rw3) > 0.004) {
            trailPoints.push(rw3);
            if (trailPoints.length > 45) trailPoints.shift();
            if (trailPoints.length >= 2) {
              trailGeom.setFromPoints(trailPoints);
            }
          }
        }
      }
      renderer.render(scene, camera);
    };
    renderLoop();

    const resizeToContainer = () => {
      if (!container) return;
      const w = Math.max(container.clientWidth, 1);
      const h = Math.max(container.clientHeight, 1);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    const ro = new ResizeObserver(resizeToContainer);
    ro.observe(container);

    return () => {
      cancelAnimationFrame(animId);
      ro.disconnect();
      dom.removeEventListener("mousedown", onDown);
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
      dom.removeEventListener("wheel", onWheel);
      renderer.dispose();
      if (dom.parentNode === container) container.removeChild(dom);
    };
  }, []);

  const pred = frame?.prediction;
  const dec = frame?.decision;
  const safety = dec?.safety_status;
  const minDist = frame?.scene?.human_robot_min_distance_m;

  return (
    <div
      className={`relative w-full overflow-hidden bg-[#07090e] ${
        cinemaMode
          ? "h-[calc(100vh-146px)] min-h-[460px] rounded-t-xl"
          : "h-[420px] rounded-lg border border-[#222a36]"
      }`}
    >
      <div ref={mountRef} className="h-full w-full cursor-grab active:cursor-grabbing" />

      {/* Minimal Top-Left Floating Camera Controls */}
      <div className="absolute left-3.5 top-3.5 flex flex-wrap items-center gap-1.5">
        <div className="flex items-center gap-1 rounded-full border border-white/10 bg-black/55 p-1 backdrop-blur-md">
          <Camera className="ml-2 mr-1 h-3.5 w-3.5 text-slate-400" />
          {(Object.keys(CAMERA_PRESETS) as CameraPreset[]).map((p) => (
            <button
              key={p}
              onClick={() => selectPreset(p)}
              className={`rounded-full px-2.5 py-1 text-[11px] font-medium transition ${
                preset === p
                  ? "bg-white/15 text-white shadow-sm"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              {CAMERA_PRESETS[p].label}
            </button>
          ))}
        </div>

        <button
          onClick={() => setShowXray((v) => !v)}
          title="Toggle kinematic skeleton & gaze vector overlay"
          className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1.5 text-[11px] font-medium backdrop-blur-md transition ${
            showXray
              ? "border-amber-400/50 bg-amber-500/20 text-amber-200"
              : "border-white/10 bg-black/55 text-slate-300 hover:text-white"
          }`}
        >
          <Layers className="h-3.5 w-3.5" />
          X-Ray
        </button>

        <button
          onClick={() => setShowHud((v) => !v)}
          title="Toggle live narrative subtitles"
          className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1.5 text-[11px] font-medium backdrop-blur-md transition ${
            showHud
              ? "border-sky-400/40 bg-sky-500/15 text-sky-200"
              : "border-white/10 bg-black/55 text-slate-400 hover:text-white"
          }`}
        >
          {showHud ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
          HUD
        </button>
      </div>

      {/* Top-Right Subtle Live Safety Pill */}
      {frame && showHud && (
        <div className="pointer-events-none absolute right-3.5 top-3.5 flex items-center gap-2 rounded-full border border-white/10 bg-black/55 px-3 py-1.5 text-[11px] backdrop-blur-md tabular-nums">
          <span
            className={`h-2 w-2 rounded-full ${
              safety?.estop_active || safety?.is_safe === false
                ? "bg-rose-500"
                : safety && safety.speed_scale < 1.0
                  ? "bg-amber-400"
                  : "bg-emerald-400"
            }`}
          />
          <span className="font-medium text-slate-200">
            {safety?.estop_active
              ? "E-STOP ENGAGED"
              : safety?.is_safe === false
                ? "SAFETY HOLD"
                : `${dec?.task_state?.replace(/_/g, " ") ?? "idle"}`}
          </span>
          {minDist !== undefined && (
            <span className="border-l border-white/15 pl-2 font-mono text-slate-400">
              {minDist.toFixed(2)}m
            </span>
          )}
        </div>
      )}

      {/* Optional In-Memory Live Webcam PiP Monitor */}
      {isWebcamLive && (
        <div className="absolute bottom-16 right-3.5 z-20 w-56 overflow-hidden rounded-lg border border-sky-500/45 bg-[#080c12]/92 shadow-2xl backdrop-blur-md">
          {webcamPreviewUrl ? (
            <img src={webcamPreviewUrl} alt="Live local webcam pose" className="block h-36 w-full object-cover" />
          ) : (
            <div className="flex h-36 items-center justify-center px-2 text-center font-mono text-[10px] text-sky-300">
              Initializing local webcam...
            </div>
          )}
          <div className="flex items-center justify-between border-t border-white/10 px-2.5 py-1 font-mono text-[10px] text-slate-300">
            <span className="flex items-center gap-1.5 text-emerald-300">
              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-emerald-400" />
              {frame?.human.locked_target ? "FIST LOCKED" : "LOCAL CAM"}
            </span>
            <span className="rounded bg-white/10 px-1.5 py-0.5 text-[9px] uppercase text-sky-300">
              {frame?.human.locked_target
                ? frame.human.locked_target.replace("_", " ")
                : frame?.human.aim_target && frame.human.aim_target !== "none"
                  ? `aim: ${frame.human.aim_target.replace("_", " ")}`
                  : `${frame ? Math.round(frame.human.tracking_confidence * 100) : 0}%`}
            </span>
          </div>
          <div className="border-t border-white/10 bg-black/55 px-2.5 py-1.5 text-[10px] leading-snug text-slate-300">
            {frame?.human.locked_target ? (
              <div className="font-medium text-emerald-300">
                Locked! Drop arm & relax — hold Open Palm to cancel.
              </div>
            ) : (
              <>
                <div className="font-medium text-sky-300">
                  1. Move hand to aim (beacon highlights)
                </div>
                <div className="text-slate-400">
                  2. Make a FIST to lock & relax arm
                </div>
              </>
            )}
            {dec?.reason && (
              <div className="mt-1 truncate font-mono text-[9px] text-amber-300/90" title={dec.reason}>
                {dec.reason}
              </div>
            )}
          </div>
        </div>
      )}

      {/* Cinema Subtitle Pill (Human Intent + Robot Decision narrative) */}
      {frame && showHud && (
        <div className="pointer-events-none absolute bottom-4 left-1/2 flex -translate-x-1/2 flex-wrap items-center justify-center gap-3 rounded-full border border-white/10 bg-black/65 px-4 py-2 text-xs shadow-2xl backdrop-blur-md">
          <div className="flex items-center gap-2">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
              Predicted Intent
            </span>
            <span className="font-mono font-semibold text-sky-300">
              {pred ? pred.predicted_action.replace(/_/g, " ") : "observing"}
            </span>
            {pred && pred.target_object !== "none" && (
              <span className="rounded-full bg-violet-500/20 px-2 py-0.5 font-mono text-[11px] text-violet-200">
                {pred.target_object.replace(/_/g, " ")}
              </span>
            )}
            {pred && (
              <span className="font-mono text-[11px] text-slate-400 tabular-nums">
                {(pred.confidence * 100).toFixed(0)}%
              </span>
            )}
          </div>

          <span className="h-3.5 w-px bg-white/15" />

          <div className="flex items-center gap-2">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
              Robot
            </span>
            <span
              className={`font-mono font-semibold uppercase ${
                dec?.decision === "abort"
                  ? "text-rose-400"
                  : dec?.decision === "replan"
                    ? "text-amber-300"
                    : dec?.decision === "retrieve_component" || dec?.decision === "prepare_handover"
                      ? "text-emerald-300"
                      : "text-slate-200"
              }`}
            >
              {dec?.decision?.replace(/_/g, " ") ?? "observe"}
            </span>
          </div>
        </div>
      )}
    </div>
  );
};
