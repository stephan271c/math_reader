"""Download and atomically publish the current mathematics Wikipedia ZIM."""

from __future__ import annotations

import argparse
from pathlib import Path

from app.external_sources.wikipedia_update import (
    discover_latest_wikipedia_metalink,
    update_wikipedia_archive,
)


DEFAULT_INDEX_URL = "https://download.kiwix.org/zim/wikipedia/"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "destination",
        type=Path,
        help="Configured active .zim path; an existing file is replaced atomically.",
    )
    parser.add_argument(
        "--index-url",
        default=DEFAULT_INDEX_URL,
        help="Kiwix directory containing dated mathematics ZIM snapshots.",
    )
    args = parser.parse_args()
    metalink_url = discover_latest_wikipedia_metalink(args.index_url)
    result = update_wikipedia_archive(
        metalink_url=metalink_url,
        destination=args.destination,
    )
    print(
        f"Published {result.filename} at {result.path} "
        f"({result.size} bytes, sha256={result.sha256})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
