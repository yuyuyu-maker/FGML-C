"""Shared data path defaults. Override via CLI flags or environment variables."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


# Example: export FGMLC_IMAGES_DIR=/path/to/galaxy/images
IMAGES = _env("FGMLC_IMAGES_DIR")
FEATURES = _env("FGMLC_FEATURES_CSV", str(ROOT / "data" / "attributes_cleaned_dropna.csv"))
MERGED = _env("FGMLC_MERGED_CSV", str(ROOT / "data" / "class28_merged_data.csv"))
