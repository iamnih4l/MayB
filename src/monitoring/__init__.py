"""FastAPI + WebSocket real-time telemetry and experiment control backend for MayB."""

from src.monitoring.server import app, create_app

__all__ = ["app", "create_app"]
