"""Run one bounded alignment performance case, forwarding its own arguments."""

from __future__ import annotations

import argparse
import runpy
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "case",
        choices=(
            "document_preparation",
            "ordered_alignment",
            "statement_search",
            "fuzzy_candidates",
            "block_preparation",
            "selection_expansion",
        ),
    )
    args, remaining = parser.parse_known_args()
    module_name = f"scripts.benchmarks.alignment_performance.{args.case}"
    sys.argv = [module_name, *remaining]
    runpy.run_module(module_name, run_name="__main__")


if __name__ == "__main__":
    main()
