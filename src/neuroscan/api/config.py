"""Configuration for the NeuroScan FastAPI backend."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class APISettings:
    """Environment-driven API settings without hardcoded secrets."""

    service_name: str = "NeuroScan API"
    version: str = "0.1.0"
    checkpoint_path: str | None = None
    device: str | None = None
    max_upload_bytes: int = 10 * 1024 * 1024  # 10 MiB
    cors_origins: tuple[str, ...] = ("http://localhost:3000",)
    experiments_dir: str = "artifacts/experiments"


def load_api_settings() -> APISettings:
    """Load API settings from environment variables."""
    ckpt = os.getenv("NEUROSCAN_CHECKPOINT_PATH", "").strip() or None
    device = os.getenv("NEUROSCAN_DEVICE", "").strip() or None
    max_bytes_raw = os.getenv("NEUROSCAN_MAX_UPLOAD_BYTES", "").strip()
    max_upload_bytes = int(max_bytes_raw) if max_bytes_raw else 10 * 1024 * 1024

    cors_raw = os.getenv("NEUROSCAN_CORS_ORIGINS", "http://localhost:3000").strip()
    cors_origins = tuple(
        origin.strip() for origin in cors_raw.split(",") if origin.strip()
    )

    return APISettings(
        checkpoint_path=ckpt,
        device=device,
        max_upload_bytes=max_upload_bytes,
        cors_origins=cors_origins,
        experiments_dir=os.getenv("NEUROSCAN_EXPERIMENTS_DIR", "artifacts/experiments"),
    )
