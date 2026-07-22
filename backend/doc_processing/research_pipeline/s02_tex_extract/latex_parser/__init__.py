"""Compatibility namespace for the promoted production TeX parser.

Research imports retain their historical module names while Python resolves the
implementation from :mod:`doc_processing.tex_source.latex_parser`.
"""

from pathlib import Path


__path__ = [str(Path(__file__).resolve().parents[3] / "tex_source" / "latex_parser")]
