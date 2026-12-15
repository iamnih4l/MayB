"""Unified launcher starting the MayB FastAPI + MuJoCo backend and serving the Research Console."""

from __future__ import annotations

import os
import sys
import webbrowser
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    host = os.getenv("MAYB_API_HOST", "127.0.0.1")
    port = int(os.getenv("MAYB_API_PORT", "8000"))
    dist_dir = ROOT / "dashboard" / "dist"

    print("============================================================")
    print("  MayB — Anticipatory Human-Robot Collaboration  ")
    print("  Mode: Simulation-Only (/sim/mayb | MuJoCo 7-DOF Panda)    ")
    print("============================================================")
    if dist_dir.exists():
        print(f"Dashboard & API serving at: http://{host}:{port}")
    else:
        print(f"API serving at: http://{host}:{port} (run 'npm run build' in dashboard/ for static UI)")

    if os.getenv("MAYB_OPEN_BROWSER", "false").lower() == "true":
        webbrowser.open(f"http://{host}:{port}")

    uvicorn.run("src.monitoring.server:app", host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
