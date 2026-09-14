"""Real prefork worker bootstrap with a local corpus and deterministic inference.

Only the database schema and embedding provider are adapted for the test. Task
registration, admission, heartbeat, publication, and Celery delivery are real.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
import time


def main() -> None:
    configuration = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    from tests.postgres_support import validated_postgres_test_url

    validated_postgres_test_url(configuration["environment"]["DATABASE_URL"])
    schema = configuration["schema"]
    if re.fullmatch(r"test_[0-9a-f]{32}", schema) is None:
        raise ValueError("Worker tests require an isolated PostgreSQL schema.")
    os.environ.update(configuration["environment"])
    control = Path(configuration["control"])

    import app.db.session as session_module

    create_async_engine = session_module.create_async_engine

    def create_schema_engine(*args, **kwargs):
        kwargs["connect_args"] = {
            "server_settings": {"search_path": f"{schema},public"},
            "statement_cache_size": 0,
        }
        return create_async_engine(*args, **kwargs)

    session_module.create_async_engine = create_schema_engine

    from celery import signals

    from app.celery_app import celery_app
    import app.external_sources.tasks as task_module

    def record(event: dict) -> None:
        with (control / "events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"pid": os.getpid(), **event}) + "\n")

    class LocalEmbeddingRuntime:
        def embed_texts(self, texts: list[str], **_: object) -> list[list[float]]:
            record({"event": "embedding", "texts": texts})
            if any("BLOCK_UNCOMMITTED" in text for text in texts):
                (control / "blocked.json").write_text(
                    json.dumps({"pid": os.getpid()}), encoding="utf-8"
                )
                deadline = time.monotonic() + 90
                while not (control / "release").exists():
                    if time.monotonic() > deadline:
                        raise TimeoutError(
                            "Test did not release the embedding barrier."
                        )
                    time.sleep(0.05)
            return [[1.0] * 1024 for _ in texts]

        def embed_query(self, query: str) -> list[float]:
            del query
            return [1.0] * 1024

    task_module.embedding_runtime = LocalEmbeddingRuntime()

    @signals.worker_ready.connect(weak=False)
    def record_ready(**_: object) -> None:
        record({"event": "ready"})

    @signals.task_postrun.connect(weak=False)
    def record_delivery(*, args, state, **_: object) -> None:
        record({"event": "postrun", "args": args, "state": state})

    celery_app.worker_main(
        [
            "worker",
            "--pool=prefork",
            "--concurrency=1",
            "--prefetch-multiplier=1",
            "--queues=math_reader.external_sources",
            "--without-gossip",
            "--without-mingle",
            "--loglevel=INFO",
            f"--hostname=external-source-test@{schema}",
        ]
    )


if __name__ == "__main__":
    main()
