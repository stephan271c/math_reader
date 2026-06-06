#!/usr/bin/env python3
"""Stage-6 script entrypoint for statement verification CLI."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from doc_processing.research_pipeline.s06_analysis.statement_verifier.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
