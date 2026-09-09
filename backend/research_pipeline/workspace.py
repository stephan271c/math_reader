"""Default locations for the external, file-backed research workspace."""

from __future__ import annotations

from pathlib import Path


_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DATA_ROOT = _REPOSITORY_ROOT / "data"
DEFAULT_PROCESSED_OUTPUT_ROOT = _REPOSITORY_ROOT / "processed_output"
DEFAULT_REPORTS_ROOT = _REPOSITORY_ROOT / "reports"
