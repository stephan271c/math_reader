#!/usr/bin/env python3
"""Stage-6 script entrypoint for statement verification CLI."""

from .statement_verifier.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
