from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import yaml

# repository root = two levels up from src/messwaste/config.py
ROOT = Path(__file__).resolve().parents[2]
PARAMS_FILE = ROOT / "params.yaml"


def load_params(path: str | Path | None = None) -> dict[str, Any]:
    """Read and return ``params.yaml`` as a plain dictionary."""
    p = Path(path) if path is not None else PARAMS_FILE
    with open(p, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def resolve(relative_path: str) -> Path:
    """Turn a path from params.yaml into an absolute path inside the repo."""
    return (ROOT / relative_path).resolve()


def sha256_of(path: str | Path) -> str:
    """SHA-256 of a file, read in chunks (used for ``data_sha256`` in MLflow)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
