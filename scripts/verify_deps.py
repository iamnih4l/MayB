"""Verify MayB runtime dependencies, model checkpoints, assets, and ROS 2 files."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    required_pkgs = [
        "mujoco",
        "robot_descriptions",
        "torch",
        "numpy",
        "scipy",
        "pandas",
        "sklearn",
        "matplotlib",
        "cv2",
        "mediapipe",
        "fastapi",
        "uvicorn",
        "websockets",
        "pydantic",
        "yaml",
        "pytest",
        "httpx",
    ]
    missing = []
    for pkg in required_pkgs:
        try:
            importlib.import_module(pkg)
            print(f"[OK] Python package: {pkg}")
        except Exception as exc:
            print(f"[FAIL] Python package {pkg}: {exc}")
            missing.append(pkg)

    required_paths = [
        ROOT / "configs" / "mayb_default.yaml",
        ROOT / "models" / "robots" / "franka_emika_panda" / "panda.xml",
        ROOT / "dashboard" / "dist" / "index.html",
        ROOT / "ros2_ws" / "src" / "mayb_interfaces" / "CMakeLists.txt",
        ROOT / "ros2_ws" / "src" / "mayb_bringup" / "launch" / "mayb_sim.launch.py",
    ]
    for path in required_paths:
        if path.exists():
            print(f"[OK] Asset/Path: {path.relative_to(ROOT)}")
        else:
            print(f"[WARN] Missing Path: {path.relative_to(ROOT)}")

    ckpt_dir = ROOT / "models" / "checkpoints"
    ckpts = sorted(ckpt_dir.glob("*_best.pt"))
    if ckpts:
        for c in ckpts:
            print(f"[OK] Trained Checkpoint: {c.relative_to(ROOT)}")
    else:
        print("[WARN] No trained checkpoints found in models/checkpoints/ yet.")

    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
