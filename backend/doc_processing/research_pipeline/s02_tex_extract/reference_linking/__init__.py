"""Compatibility namespace for promoted TeX reference-linking primitives."""

from pathlib import Path


__path__ = [
    str(Path(__file__).resolve().parents[3] / "tex_source" / "reference_linking")
]
