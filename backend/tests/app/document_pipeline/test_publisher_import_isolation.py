"""The HTTP producer can import and publish without worker initialization."""

from pathlib import Path
import subprocess
import sys
import textwrap

from tests.safety import sanitized_subprocess_env


def test_api_publisher_composes_and_publishes_without_worker_imports() -> None:
    script = """
        import asyncio
        import importlib.abc
        import os
        import sys
        from types import SimpleNamespace
        from uuid import uuid4

        forbidden = {
            "app.celery_app",
            "app.document_pipeline.tasks",
            "app.external_sources.tasks",
            "app.ingestion.ocr_providers.composition",
            "app.rag.embeddings",
        }

        class NoWorkerImports(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                assert fullname not in forbidden, fullname

        sys.meta_path.insert(0, NoWorkerImports())
        os.environ["CELERY_BROKER_URL"] = "memory://"

        from app.api.dependencies import (
            get_metadata_phase_publisher,
            get_extraction_handoff_dispatcher,
            get_admitted_rag_phase_dispatcher,
        )
        from app.core.config import Settings, DOCUMENT_PIPELINE_QUEUE_NAME
        from app.document_pipeline.publication import dispatch_pipeline_task
        from app.document_pipeline.task_names import (
            DOCUMENT_OCR_TASK_NAME, DOCUMENT_STATEMENTS_TASK_NAME,
            DOCUMENT_METADATA_TASK_NAME, DOCUMENT_RAG_TASK_NAME,
        )

        settings = Settings(_env_file=None, celery_broker_url="memory://")
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(
            settings=settings, session_factory=object(),
        )))
        publisher = get_metadata_phase_publisher(request)
        assert get_extraction_handoff_dispatcher(request).publisher.celery_app is publisher.celery_app
        assert get_admitted_rag_phase_dispatcher(request).publisher.celery_app is publisher.celery_app
        assert publisher.celery_app.conf.task_serializer == "json"
        assert publisher.celery_app.conf.accept_content == ["json"]
        assert publisher.celery_app.conf.broker_transport_options == {
            "visibility_timeout": max(
                settings.statement_task_time_limit_seconds,
                settings.rag_task_time_limit_seconds,
                settings.external_source_task_time_limit_seconds,
            ) + 300,
        }
        document_id, generation_id, run_token, attempt_id = (uuid4() for _ in range(4))
        reference = {"provider_slug": "openai", "remote_model_id": "test-model"}
        messages = []
        for spec, task_name, args in (
            (publisher.ocr_dispatch, DOCUMENT_OCR_TASK_NAME, [reference]),
            (publisher.statement_dispatch, DOCUMENT_STATEMENTS_TASK_NAME, [reference]),
            (publisher.metadata_dispatch, DOCUMENT_METADATA_TASK_NAME, [reference, attempt_id]),
        ):
            dispatch = dispatch_pipeline_task(
                spec=spec,
                celery_app=publisher.celery_app,
                document_id=document_id,
                expected_generation_id=generation_id,
                task_args=args,
                parent_request_id="req_api",
            )
            messages.append((task_name, dispatch, [document_id, *args], {}))
        dispatch = asyncio.run(publisher.dispatch_rag(
            document_id, run_token=run_token,
            expected_generation_id=generation_id, parent_request_id="req_api",
        ))
        messages.append((DOCUMENT_RAG_TASK_NAME, dispatch, [document_id], {"rag_run_token": run_token}))

        with publisher.celery_app.connection_for_read() as connection:
            with connection.SimpleQueue(DOCUMENT_PIPELINE_QUEUE_NAME) as queue:
                for task_name, dispatch, args, extra_headers in messages:
                    message = queue.get(block=False)
                    assert message.content_type == "application/json"
                    assert message.delivery_info["routing_key"] == DOCUMENT_PIPELINE_QUEUE_NAME
                    assert message.headers["task"] == task_name
                    assert message.headers["id"] == dispatch.celery_task_id
                    assert message.properties["correlation_id"] == dispatch.celery_task_id
                    assert message.headers["parent_request_id"] == "req_api"
                    assert message.headers["pipeline_generation_id"] == generation_id
                    for key, value in extra_headers.items():
                        assert message.headers[key] == value
                    assert message.payload[0] == args
                    assert message.payload[1] == {}
                    message.ack()
        assert not forbidden.intersection(sys.modules)
    """
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        cwd=Path(__file__).resolve().parents[3],
        capture_output=True,
        env=sanitized_subprocess_env(),
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
