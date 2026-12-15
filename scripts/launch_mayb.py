"""Unified launcher starting the MayB FastAPI + MuJoCo backend and serving the Research Console."""

from __future__ import annotations

import os
import socket
import sys
import webbrowser
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _is_port_occupied(host: str, port: int) -> bool:
    probe_host = "127.0.0.1" if host in {"0.0.0.0", ""} else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.25)
        if sock.connect_ex((probe_host, port)) == 0:
            return True
    # Also verify bind exclusivity so Windows 0.0.0.0 listeners do not shadow 127.0.0.1
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            srv.bind((host, port))
            return False
        except OSError:
            return True


def _select_available_port(host: str, preferred_port: int, search_span: int = 50) -> int:
    for offset in range(search_span):
        candidate = preferred_port + offset
        if not _is_port_occupied(host, candidate):
            return candidate
    raise RuntimeError(f"No free TCP port found in range {preferred_port}-{preferred_port + search_span - 1}")


def main() -> None:
    host = os.getenv("MAYB_API_HOST", "127.0.0.1")
    preferred_port = int(os.getenv("MAYB_API_PORT", "8000"))
    port = _select_available_port(host, preferred_port)
    dist_dir = ROOT / "dashboard" / "dist"

    print("============================================================")
    print("  MayB — Anticipatory Human-Robot Collaboration  ")
    print("  Mode: Simulation-Only (/sim/mayb | MuJoCo 7-DOF Panda)    ")
    print("============================================================")
    if port != preferred_port:
        print(f"[Notice] Port {preferred_port} is already occupied by another process; using port {port}.")
    if dist_dir.exists():
        print(f"Dashboard & API serving at: http://{host}:{port}")
    else:
        print(f"API serving at: http://{host}:{port} (run 'npm run build' in dashboard/ for static UI)")

    if os.getenv("MAYB_OPEN_BROWSER", "false").lower() == "true":
        webbrowser.open(f"http://{host}:{port}")

    uvicorn.run("src.monitoring.server:app", host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
