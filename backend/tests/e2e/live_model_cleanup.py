"""Delete only projects recorded by a live run, using normal lifecycle APIs.

This command never calls a model. A retained manifest can be retried against
the development API after an interrupted run or failed cleanup.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from uuid import UUID


PROJECT_NAME = re.compile(
    # Retained journals from before the scenario rename must remain retryable.
    r"Live (zai|openrouter) (sources|cech|arxiv) "
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12} Project"
)


def cleanup_projects(manifest: Path, api_origin: str) -> int:
    names = manifest.read_text(encoding="utf-8").splitlines()
    # Validate the whole journal before making any destructive request.
    if any(PROJECT_NAME.fullmatch(name) is None for name in names):
        raise ValueError("Invalid live-project manifest; refusing cleanup.")
    pending: list[str] = []
    for name in names:
        try:
            query = urlencode({"name": name})
            with urlopen(
                f"{api_origin.rstrip('/')}/api/v1/projects?{query}", timeout=30
            ) as response:
                projects = json.load(response)
            if not isinstance(projects, list) or len(projects) > 1:
                raise ValueError("Expected at most one exact project match.")
            if projects:
                project = projects[0]
                if project["name"] != name:
                    raise ValueError("Project lookup returned a different name.")
                project_id = UUID(project["id"])
                request = Request(
                    f"{api_origin.rstrip('/')}/api/v1/projects/{project_id}",
                    method="DELETE",
                )
                try:
                    with urlopen(request, timeout=60) as response:
                        if response.status != 204:
                            raise ValueError("Project deletion did not return 204.")
                except HTTPError as exc:
                    if exc.code != 404:
                        raise
        except (HTTPError, URLError, OSError, ValueError, KeyError, TypeError) as exc:
            # Do not print response bodies or URLs containing untrusted data.
            print(
                f"Live-project cleanup failed for {name}: {type(exc).__name__}",
                file=sys.stderr,
            )
            pending.append(name)

    temporary = manifest.with_suffix(".tmp")
    temporary.write_text("".join(f"{name}\n" for name in pending), encoding="utf-8")
    temporary.replace(manifest)
    return 1 if pending else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--api-origin", required=True)
    args = parser.parse_args()
    return cleanup_projects(args.manifest, args.api_origin)


if __name__ == "__main__":
    raise SystemExit(main())
