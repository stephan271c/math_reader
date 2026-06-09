from __future__ import annotations

from pathlib import Path
import subprocess


REPO_ROOT = Path(__file__).resolve().parents[2]
DEV_SCRIPT = REPO_ROOT / "scripts" / "dev.sh"
README = REPO_ROOT / "README.md"


def test_dev_script_has_valid_bash_syntax() -> None:
    result = subprocess.run(
        ["bash", "-n", "scripts/dev.sh"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


def test_dev_script_stops_worker_before_infra_and_migrations() -> None:
    script = DEV_SCRIPT.read_text(encoding="utf-8")
    main_start = script.index("main() {")

    stop_worker = script.index("  stop_celery_worker", main_start)
    start_infra = script.index(
        '(cd "$ROOT" && docker compose up -d postgres redis ocr)',
        main_start,
    )
    run_migrations = script.index("  run_migrations", main_start)
    start_worker = script.index("  start_celery_worker", main_start)

    assert "docker compose stop celery_worker" in script
    assert stop_worker < start_infra < run_migrations < start_worker


def test_readme_documents_local_startup_and_maintenance_contracts() -> None:
    readme = README.read_text(encoding="utf-8")
    normalized = " ".join(readme.split())

    assert "./scripts/dev.sh" in readme
    assert "canonical local startup and migration path" in normalized
    assert "uv run alembic upgrade head" in readme
    assert "host-owned and current before starting workers" in normalized
    assert (
        "Do not start `celery_worker` directly unless migrations are known to be current."
        in readme
    )
    assert "best-effort pruning and extraction config cleanup" in normalized
    assert "background on startup" in normalized
    assert "API readiness does not wait on retention deletes" in normalized
