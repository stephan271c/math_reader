"""Compatibility namespace for promoted TeX scanning utilities."""

from pathlib import Path


__path__ = [str(Path(__file__).resolve().parents[3] / "tex_source" / "latex_utils")]
