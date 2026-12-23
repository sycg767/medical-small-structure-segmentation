"""Runtime configuration for MicroSeg Studio backend."""

import os
from dataclasses import dataclass
from pathlib import Path

from shared.paths import ROOT


@dataclass
class Settings:
    device: str = os.environ.get("MICROSEG_DEVICE", "cuda:0")
    allow_mock: bool = os.environ.get("MICROSEG_ALLOW_MOCK", "1") == "1"
    host: str = os.environ.get("MICROSEG_HOST", "127.0.0.1")
    port: int = int(os.environ.get("MICROSEG_PORT", "8000"))
    frontend_dist: Path = ROOT / "web" / "frontend" / "dist"


settings = Settings()
