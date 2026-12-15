"""AURA Host Environment & Dependency Inspection Script."""

from __future__ import annotations

import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def _run_cmd(cmd: list[str]) -> dict[str, Any]:
    try:
        resolved = shutil.which(cmd[0])
        actual_cmd = [resolved, *cmd[1:]] if resolved else cmd
        proc = subprocess.run(actual_cmd, capture_output=True, text=True, timeout=5, check=False)
        return {
            "available": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip()[:500],
            "stderr": proc.stderr.strip()[:500],
        }
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def inspect_environment() -> dict[str, Any]:
    packages = [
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
        "rclpy",
    ]
    pkg_status: dict[str, Any] = {}
    for name in packages:
        try:
            mod = importlib.import_module(name)
            pkg_status[name] = {
                "installed": True,
                "version": getattr(mod, "__version__", "unknown"),
            }
        except Exception as exc:
            pkg_status[name] = {"installed": False, "error": str(exc)}

    cuda_info: dict[str, Any] = {"available": False}
    try:
        import torch

        cuda_info = {
            "available": bool(torch.cuda.is_available()),
            "torch_version": torch.__version__,
            "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
    except Exception:
        pass

    disk = shutil.disk_usage(Path.cwd())
    report = {
        "os": platform.platform(),
        "python": sys.version,
        "executable": sys.executable,
        "cpu_count": os.cpu_count(),
        "disk_free_gb": round(disk.free / (1024**3), 2),
        "cuda": cuda_info,
        "packages": pkg_status,
        "tools": {
            "node": _run_cmd(["node", "-v"]),
            "npm": _run_cmd(["npm", "-v"]),
            "git": _run_cmd(["git", "--version"]),
            "nvidia_smi": _run_cmd(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]),
            "ros2": _run_cmd(["ros2", "--help"]),
        },
    }
    return report


if __name__ == "__main__":
    result = inspect_environment()
    print(json.dumps(result, indent=2))
