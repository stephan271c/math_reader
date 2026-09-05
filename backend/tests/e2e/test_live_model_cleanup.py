from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Thread
from urllib.parse import parse_qs, urlsplit

import pytest

from tests.e2e.live_model_cleanup import cleanup_projects


pytestmark = [pytest.mark.component, pytest.mark.fast, pytest.mark.loopback]

NAME = "Live zai sources 11111111-1111-4111-8111-111111111111 Project"
OTHER_NAME = "Live openrouter arxiv 22222222-2222-4222-8222-222222222222 Project"
PROJECT_ID = "33333333-3333-4333-8333-333333333333"
OTHER_ID = "44444444-4444-4444-8444-444444444444"


@pytest.fixture
def project_api():
    projects = {NAME: PROJECT_ID, OTHER_NAME: OTHER_ID, "My project": "untouched"}
    requests: list[tuple[str, str]] = []
    failures: set[str] = set()
    mismatched_names: set[str] = set()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(("GET", self.path))
            name = parse_qs(urlsplit(self.path).query)["name"][0]
            matches = []
            if name in projects:
                matches = [
                    {
                        "id": projects[name],
                        "name": "My project" if name in mismatched_names else name,
                    }
                ]
            body = json.dumps(matches).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def do_DELETE(self):
            requests.append(("DELETE", self.path))
            project_id = self.path.rsplit("/", 1)[-1]
            if project_id in failures:
                self.send_response(503)
            else:
                name = next(
                    (name for name, value in projects.items() if value == project_id),
                    None,
                )
                if name is None:
                    self.send_response(404)
                else:
                    del projects[name]
                    self.send_response(204)
            self.end_headers()

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield (
            f"http://127.0.0.1:{server.server_port}",
            projects,
            requests,
            failures,
            mismatched_names,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize("scenario", ["sources", "cech"])
def test_cleanup_deletes_only_journaled_project_and_can_repeat(
    tmp_path: Path, project_api, scenario: str
):
    origin, projects, requests, _, _ = project_api
    name = NAME.replace("sources", scenario)
    projects[name] = projects.pop(NAME)
    manifest = tmp_path / "projects.txt"
    manifest.write_text(f"{name}\n")

    assert cleanup_projects(manifest, origin) == 0
    assert projects == {OTHER_NAME: OTHER_ID, "My project": "untouched"}
    assert manifest.read_text() == ""
    assert cleanup_projects(manifest, origin) == 0
    assert len(requests) == 2


def test_cleanup_retains_failure_and_continues_then_retries(
    tmp_path: Path, project_api
):
    origin, projects, _, failures, _ = project_api
    failures.add(PROJECT_ID)
    manifest = tmp_path / "projects.txt"
    manifest.write_text(f"{NAME}\n{OTHER_NAME}\n")

    assert cleanup_projects(manifest, origin) == 1
    assert manifest.read_text() == f"{NAME}\n"
    assert OTHER_NAME not in projects
    failures.clear()
    assert cleanup_projects(manifest, origin) == 0
    assert projects == {"My project": "untouched"}


def test_cleanup_handles_creation_that_never_completed(tmp_path: Path, project_api):
    origin, projects, requests, _, _ = project_api
    del projects[NAME]
    manifest = tmp_path / "projects.txt"
    manifest.write_text(f"{NAME}\n")

    assert cleanup_projects(manifest, origin) == 0
    assert manifest.read_text() == ""
    assert [method for method, _ in requests] == ["GET"]


def test_cleanup_refuses_mismatched_lookup(tmp_path: Path, project_api):
    origin, projects, requests, _, mismatched_names = project_api
    mismatched_names.add(NAME)
    manifest = tmp_path / "projects.txt"
    manifest.write_text(f"{NAME}\n")

    assert cleanup_projects(manifest, origin) == 1
    assert NAME in projects
    assert [method for method, _ in requests] == ["GET"]
    assert manifest.read_text() == f"{NAME}\n"


def test_cleanup_validates_entire_manifest_before_deleting(tmp_path: Path, project_api):
    origin, _, requests, _, _ = project_api
    manifest = tmp_path / "projects.txt"
    manifest.write_text(f"{NAME}\nMy project\n")

    with pytest.raises(ValueError, match="Invalid live-project manifest"):
        cleanup_projects(manifest, origin)
    assert requests == []
