"""Download and atomically publish the current mathematics Wikipedia ZIM."""

from __future__ import annotations

import argparse
from pathlib import Path

from app.external_sources.wikipedia_update import update_wikipedia_archive


DEFAULT_METALINK_URL = (
    "https://download.kiwix.org/zim/wikipedia/"
    "wikipedia_en_mathematics_nopic_2026-06.zim.meta4"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "destination",
        type=Path,
        help="Configured active .zim path; an existing file is replaced atomically.",
    )
    parser.add_argument(
        "--metalink-url",
        default=DEFAULT_METALINK_URL,
        help="Kiwix .zim.meta4 URL (defaults to the current evaluated snapshot).",
    )
    args = parser.parse_args()
    result = update_wikipedia_archive(
        metalink_url=args.metalink_url,
        destination=args.destination,
    )
    print(
        f"Published {result.filename} at {result.path} "
        f"({result.size} bytes, sha256={result.sha256})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
