"""Shared data path defaults. Override via CLI flags or environment variables."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


# Example: export FGMLC_IMAGES_DIR=your_path/images
IMAGES = _env("FGMLC_IMAGES_DIR", "your_path/images")
FEATURES = _env("FGMLC_FEATURES_CSV", "your_path/attributes.csv")
MERGED = _env("FGMLC_MERGED_CSV", "your_path/labels.csv")
