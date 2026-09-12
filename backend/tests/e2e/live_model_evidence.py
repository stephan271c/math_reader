"""Server-side preflight and checkpoint evidence for live-model browser tests.

This helper deliberately keeps credentials and model-visible tool payloads out of
Playwright.  It emits only bounded, secret-free summaries for the explicitly
invoked, non-gating external smoke lane. The lane validates live boundaries and
does not require any particular article or paper identity.
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Mapping, Sequence
import json
import os
import sys
from typing import Any, Literal
from urllib.parse import quote
from uuid import UUID

import httpx
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from litellm import supports_function_calling
from redis.asyncio import Redis
from sqlalchemy import func, select

from app.arxiv.admission import ArxivRequestGate
from app.arxiv.client import build_httpx_client
from app.arxiv.research import ArxivResearchService
from app.chat.agent.chat_model import create_chat_model
from app.chat.agent.checkpoint_history import PdfChatCheckpointHistory
from app.chat.agent.checkpointer import generate_checkpointer
from app.chat.agent.pdf_chat import create_pdf_chat_agent
from app.chat.agent.tool.registration import (
    build_pdf_chat_tools,
    canonicalize_pdf_chat_tool_input,
)
from app.chat.assistant_payloads import PDF_CHAT_TOOL_INPUT_TYPES
from app.chat.agent.provider_retry import PROVIDER_RETRY_COUNT_METADATA_KEY
from app.chat.repository import ChatRepository
from app.chat.message_parts import message_parts_from_storage
from app.chat.message_parts_v1 import (
    MessagePartsDocumentV1,
    StoredExternalSourceToolResultPart,
    StoredTextPart,
    StoredToolErrorPart,
    StoredToolOutputPart,
)
from app.chat.streaming.langchain_adapter import content_to_text
from app.chat.streaming.tool_parts import (
    ChatStreamArtifactContractError,
    tool_output_result,
)
from app.core.config import Settings, get_settings
from app.db.session import task_session_factory_context
from app.external_sources.models import (
    ExternalSourceDocument,
    ExternalSourceSearchChunk,
    ExternalSourceSyncState,
)
from app.external_sources.indexing import external_source_index_fingerprint
from app.external_sources.service import search_external_sources
from app.llm_registry.adapter_compatibility import effective_adapter_family
from app.llm_registry.contracts import ProviderModelRef
from app.llm_registry.provider_catalog import provider_descriptor
from app.llm_registry.route_authority import LlmTaskRouter
from app.llm_registry.task_routing import LlmTaskKind, ResolvedLlmRoute
from app.rag.embeddings import EmbeddingModelCache
from doc_processing.arxiv.research import ArxivSearchQuery


LIVE_GUARD = "MATH_READER_RUN_LIVE_MODEL_E2E"
LOCAL_SOURCE_SMOKE_QUERY = "category theory"
ARXIV_SMOKE_QUERY = "graph theory"
CaseKind = Literal["sources", "arxiv"]
REQUIRED_ROUTES: tuple[tuple[str, str], ...] = (
    ("zai", "glm-5.3"),
    ("openrouter", "nvidia/nemotron-3-ultra-550b-a55b:free"),
)
REQUIRED_LOCAL_SOURCES = ("nlab", "stacks")


class LiveModelEvidenceError(RuntimeError):
    """The explicitly requested live lane lacks required compatibility evidence."""


def _require_guard() -> None:
    if os.environ.get(LIVE_GUARD) != "1":
        raise LiveModelEvidenceError(
            f"Refusing live-model evidence without {LIVE_GUARD}=1."
        )


async def _json_get(client: httpx.AsyncClient, path: str) -> Any:
    response = await client.get(path)
    if not response.is_success:
        raise LiveModelEvidenceError(
            f"Preflight request {path} returned HTTP {response.status_code}."
        )
    try:
        return response.json()
    except ValueError as exc:
        raise LiveModelEvidenceError(
            f"Preflight request {path} returned malformed JSON."
        ) from exc


async def _require_registry_and_preferences(api_origin: str) -> None:
    async with httpx.AsyncClient(base_url=api_origin, timeout=20) as client:
        health = await _json_get(client, "/health")
        if health != {"status": "ok"}:
            raise LiveModelEvidenceError("Backend health response is not ready.")

        providers = await _json_get(client, "/api/v1/llm/providers")
        routes = await _json_get(client, "/api/v1/llm/route-options")
        source_settings = await _json_get(client, "/api/v1/settings/external-sources")

    if not isinstance(providers, list):
        raise LiveModelEvidenceError("Provider catalog response is malformed.")
    provider_by_slug = {
        item.get("slug"): item for item in providers if isinstance(item, Mapping)
    }
    for provider_slug, remote_model_id in REQUIRED_ROUTES:
        provider = provider_by_slug.get(provider_slug)
        if not isinstance(provider, Mapping):
            raise LiveModelEvidenceError(
                f"Required provider {provider_slug!r} is absent from the catalog."
            )
        if not provider.get("connected") or not provider.get("connection_enabled"):
            raise LiveModelEvidenceError(
                f"Provider {provider_slug!r} needs a configured, enabled server-side "
                "connection before running live-model tests."
            )
        if provider.get("catalog_error"):
            raise LiveModelEvidenceError(
                f"Provider {provider_slug!r} has a catalog error; refresh or repair "
                "the connection before running live-model tests."
            )

        async with httpx.AsyncClient(base_url=api_origin, timeout=20) as client:
            connection = await _json_get(
                client, f"/api/v1/llm/providers/{provider_slug}/connection"
            )
            model_page = await _json_get(
                client,
                f"/api/v1/llm/providers/{provider_slug}/models"
                f"?q={quote(remote_model_id)}&limit=100",
            )
        if (
            not isinstance(connection, Mapping)
            or connection.get("configured") is not True
            or connection.get("enabled") is not True
        ):
            raise LiveModelEvidenceError(
                f"Provider {provider_slug!r} has no usable encrypted server-side credential."
            )
        if not isinstance(model_page, Mapping) or not isinstance(
            model_page.get("models"), list
        ):
            raise LiveModelEvidenceError(
                f"Provider {provider_slug!r} model catalog response is malformed."
            )
        model = next(
            (
                item
                for item in model_page["models"]
                if isinstance(item, Mapping)
                and item.get("remote_model_id") == remote_model_id
            ),
            None,
        )
        if (
            not isinstance(model, Mapping)
            or model.get("enabled") is not True
            or model.get("available") is not True
            or model.get("deprecated") is not False
        ):
            raise LiveModelEvidenceError(
                f"Required model {provider_slug}/{remote_model_id} must be exact, "
                "enabled, available, and nondeprecated."
            )

        descriptor = provider_descriptor(provider_slug)
        family = effective_adapter_family(
            adapter_family=descriptor.adapter_family,
            provider=provider_slug,
            base_url=descriptor.default_base_url,
            model=remote_model_id,
        )
        if family not in {"zai", "openrouter"}:
            raise LiveModelEvidenceError(
                f"Route {provider_slug}/{remote_model_id} no longer selects a "
                "live adapter with the application's tool-binding path."
            )

    if not isinstance(routes, Mapping) or not isinstance(routes.get("models"), list):
        raise LiveModelEvidenceError("Connected route catalog response is malformed.")
    route_ids = {
        (item.get("provider_slug"), item.get("remote_model_id"))
        for item in routes["models"]
        if isinstance(item, Mapping)
    }
    missing_routes = [route for route in REQUIRED_ROUTES if route not in route_ids]
    if missing_routes:
        formatted = ", ".join(
            f"{provider}/{model}" for provider, model in missing_routes
        )
        raise LiveModelEvidenceError(
            "Required enabled live-model routes are unavailable: "
            f"{formatted}. Enable the exact IDs; no fallback is allowed."
        )

    if not isinstance(source_settings, list):
        raise LiveModelEvidenceError("External-source settings response is malformed.")
    enabled = {
        item.get("source")
        for item in source_settings
        if isinstance(item, Mapping) and item.get("enabled") is True
    }
    missing_sources = [
        source for source in (*REQUIRED_LOCAL_SOURCES, "arxiv") if source not in enabled
    ]
    if missing_sources:
        raise LiveModelEvidenceError(
            "Enable these external sources before running live-model tests: "
            + ", ".join(missing_sources)
            + "."
        )


async def _require_database_redis_and_corpora(
    *, settings: Settings, embedding_runtime: EmbeddingModelCache
) -> dict[str, int]:
    expected_index_fingerprint = external_source_index_fingerprint(settings)
    redis = Redis.from_url(settings.redis_url)
    try:
        if await redis.ping() is not True:
            raise LiveModelEvidenceError("Redis did not return PONG during preflight.")
    except Exception as exc:
        if isinstance(exc, LiveModelEvidenceError):
            raise
        raise LiveModelEvidenceError("Redis is unavailable during preflight.") from exc
    finally:
        await redis.aclose()

    counts: dict[str, int] = {}
    async with task_session_factory_context() as session_factory:
        async with session_factory() as session:
            if (
                await session.scalar(
                    select(func.count()).select_from(ExternalSourceSyncState)
                )
                is None
            ):
                raise LiveModelEvidenceError(
                    "PostgreSQL is unavailable during preflight."
                )

            for source in REQUIRED_LOCAL_SOURCES:
                state = await session.get(ExternalSourceSyncState, source)
                if (
                    state is None
                    or not state.upstream_commit
                    or state.completed_index_fingerprint != expected_index_fingerprint
                    or state.reconciliation_incomplete
                    or state.last_error_code is not None
                ):
                    raise LiveModelEvidenceError(
                        f"The {source} corpus has no complete usable synchronized "
                        "snapshot. Start the external-source worker and let its sync "
                        "finish, then rerun this command."
                    )
                document_count = await session.scalar(
                    select(func.count())
                    .select_from(ExternalSourceDocument)
                    .where(ExternalSourceDocument.source == source)
                )
                chunk_count = await session.scalar(
                    select(func.count())
                    .select_from(ExternalSourceSearchChunk)
                    .join(ExternalSourceDocument)
                    .where(ExternalSourceDocument.source == source)
                )
                if not document_count or not chunk_count:
                    raise LiveModelEvidenceError(
                        f"The {source} corpus snapshot contains no searchable documents. "
                        "Complete a local corpus sync before running live-model tests."
                    )
                counts[source] = int(document_count)

        response = await search_external_sources(
            session_factory=session_factory,
            query=LOCAL_SOURCE_SMOKE_QUERY,
            sources=REQUIRED_LOCAL_SOURCES,
            limit_per_source=1,
            settings=settings,
            embedding_runtime=embedding_runtime,
        )
        group_by_source = {group.source: group for group in response.groups}
        unusable_sources = [
            source
            for source in REQUIRED_LOCAL_SOURCES
            if (group := group_by_source.get(source)) is None
            or group.status != "success"
            or not group.results
            or not any(item.source == source for item in response.evidence)
        ]
        if unusable_sources:
            raise LiveModelEvidenceError(
                "These synchronized corpora cannot answer the live test's normal "
                "search boundary: "
                + ", ".join(unusable_sources)
                + ". Refresh the local corpora and wait for indexing to finish."
            )
    return counts


async def _require_arxiv_boundary() -> str:
    settings = get_settings()
    client = build_httpx_client(settings)
    try:
        service = ArxivResearchService(
            client,
            request_gate=ArxivRequestGate(),
            metadata_max_bytes=settings.arxiv_metadata_max_bytes,
        )
        results = await service.search(ArxivSearchQuery(ARXIV_SMOKE_QUERY, limit=5))
        probe = next(iter(results), None)
        if probe is None:
            raise LiveModelEvidenceError(
                "arXiv preflight returned no paper for the broad smoke-test topic."
            )
        read = await service.read_current(probe.versioned_arxiv_id, offset=1, limit=20)
    except Exception as exc:
        if isinstance(exc, LiveModelEvidenceError):
            raise
        raise LiveModelEvidenceError(
            "The configured arXiv search/read boundary is unavailable. Check network "
            "access and the configured arXiv user agent, then rerun the live lane."
        ) from exc
    finally:
        await client.aclose()
    if not read.text.strip():
        raise LiveModelEvidenceError(
            "The configured arXiv read boundary returned unusable paper text."
        )
    return read.versioned_arxiv_id


async def _require_live_tool_schema_binding(
    *, settings: Settings, embedding_runtime: EmbeddingModelCache
) -> None:
    """Bind the production tool set to each resolved adapter without invoking it."""

    client = build_httpx_client(settings)
    try:
        async with task_session_factory_context() as session_factory:
            tools = build_pdf_chat_tools(
                session_factory=session_factory,
                settings=settings,
                embedding_runtime=embedding_runtime,
                arxiv_research_service=ArxivResearchService(
                    client,
                    request_gate=ArxivRequestGate(),
                    session_factory=session_factory,
                    metadata_max_bytes=settings.arxiv_metadata_max_bytes,
                ),
            )
            for provider_slug, remote_model_id in REQUIRED_ROUTES:
                route_name = f"{provider_slug}/{remote_model_id}"
                try:
                    async with session_factory() as session:
                        route = await LlmTaskRouter(session).resolve_route(
                            LlmTaskKind.AGENT_CHAT,
                            settings=settings,
                            route_ref=ProviderModelRef(provider_slug, remote_model_id),
                        )
                except Exception as exc:
                    raise LiveModelEvidenceError(
                        f"Route {route_name} failed server-side route resolution."
                    ) from exc
                await _require_advertised_tool_support(route, client=client)
                try:
                    model = create_chat_model(route=route, settings=settings)
                except Exception as exc:
                    raise LiveModelEvidenceError(
                        f"Route {route_name} failed chat-adapter construction."
                    ) from exc
                try:
                    bound = model.bind_tools(tools)
                    if bound is None:
                        raise TypeError("tool binding returned no runnable")
                except Exception as exc:
                    raise LiveModelEvidenceError(
                        f"Route {route_name} failed production tool-schema binding."
                    ) from exc
    finally:
        await client.aclose()


async def _require_advertised_tool_support(
    route: ResolvedLlmRoute, *, client: httpx.AsyncClient
) -> None:
    """Require model-level tool support from the provider's available authority."""

    route_name = f"{route.provider_slug}/{route.remote_model_id}"
    if route.provider_slug == "zai":
        if supports_function_calling(
            model=f"zai/{route.remote_model_id}",
            custom_llm_provider="zai",
        ):
            return
        raise LiveModelEvidenceError(
            f"Route {route_name} is not advertised as supporting tool calls by "
            "the installed provider capability catalog."
        )
    if route.provider_slug != "openrouter":
        raise LiveModelEvidenceError(
            f"Route {route_name} has no model-level tool capability authority."
        )

    try:
        response = await client.get(
            f"{route.base_url.rstrip('/')}/models",
            headers={"Authorization": f"Bearer {route.api_key}"},
        )
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise LiveModelEvidenceError(
            f"Route {route_name} could not refresh its provider-advertised tool "
            "capabilities. Check the connected catalog and credential."
        ) from exc
    if not isinstance(payload, Mapping) or not isinstance(payload.get("data"), list):
        raise LiveModelEvidenceError(
            f"Route {route_name} returned malformed provider capability metadata."
        )
    advertised = next(
        (
            item
            for item in payload["data"]
            if isinstance(item, Mapping) and item.get("id") == route.remote_model_id
        ),
        None,
    )
    supported_parameters = (
        advertised.get("supported_parameters")
        if isinstance(advertised, Mapping)
        else None
    )
    if (
        not isinstance(supported_parameters, list)
        or "tools" not in supported_parameters
    ):
        raise LiveModelEvidenceError(
            f"Route {route_name} is not advertised as supporting tool calls by "
            "the connected provider catalog."
        )


async def preflight(api_origin: str) -> dict[str, Any]:
    _require_guard()
    settings = get_settings()
    embedding_runtime = EmbeddingModelCache(settings)
    await _require_registry_and_preferences(api_origin)
    corpus_counts = await _require_database_redis_and_corpora(
        settings=settings,
        embedding_runtime=embedding_runtime,
    )
    arxiv_probe_reference = await _require_arxiv_boundary()
    await _require_live_tool_schema_binding(
        settings=settings,
        embedding_runtime=embedding_runtime,
    )
    return {
        "status": "ready",
        "routes": [f"{provider}/{model}" for provider, model in REQUIRED_ROUTES],
        "corpus_document_counts": corpus_counts,
        "arxiv_probe_reference": arxiv_probe_reference,
        "tool_schema_binding": "verified",
    }


def _tool_calls(
    messages: Sequence[object],
) -> tuple[list[dict[str, Any]], dict[str, ToolMessage]]:
    """Build one ordered, recovery-tolerant view of checkpoint tool attempts."""

    calls: list[dict[str, Any]] = []
    results: dict[str, ToolMessage] = {}
    result_message_indexes: dict[str, int] = {}
    call_ids: set[str] = set()
    for message_index, message in enumerate(messages):
        if isinstance(message, AIMessage):
            for raw_call in message.tool_calls:
                if not isinstance(raw_call, Mapping):
                    raise LiveModelEvidenceError("Checkpoint tool call is malformed.")
                call_id = raw_call.get("id")
                name = raw_call.get("name")
                args = raw_call.get("args")
                if not isinstance(call_id, str) or not call_id.strip():
                    raise LiveModelEvidenceError("Checkpoint tool call ID is missing.")
                if not isinstance(name, str) or not isinstance(args, dict):
                    raise LiveModelEvidenceError(
                        f"Checkpoint tool call {call_id!r} has malformed arguments."
                    )
                if call_id in call_ids:
                    raise LiveModelEvidenceError(
                        f"Checkpoint tool call ID {call_id!r} is not unique."
                    )
                call_ids.add(call_id)
                try:
                    admitted = canonicalize_pdf_chat_tool_input(
                        tool_name=name, tool_input=args
                    )
                except ValueError:
                    admitted_input = None
                else:
                    admitted_input = admitted.model_dump(mode="json")
                calls.append(
                    {
                        "id": call_id,
                        "name": name,
                        "input": admitted_input,
                        "message_index": message_index,
                    }
                )
        elif isinstance(message, ToolMessage):
            if message.tool_call_id not in call_ids:
                raise LiveModelEvidenceError(
                    f"Tool result {message.tool_call_id!r} has no preceding call."
                )
            if message.tool_call_id in results:
                raise LiveModelEvidenceError(
                    f"Tool call {message.tool_call_id!r} has duplicate results."
                )
            results[message.tool_call_id] = message
            result_message_indexes[message.tool_call_id] = message_index

    if not calls:
        raise LiveModelEvidenceError("The model produced no structured tool calls.")
    for call in calls:
        result = results.get(call["id"])
        if result is None:
            raise LiveModelEvidenceError(
                f"Tool call {call['id']!r} has no correlated result."
            )
        expected_name = call["name"]
        if result.name != expected_name:
            raise LiveModelEvidenceError(
                f"Tool result {call['id']!r} does not match its call name."
            )
        try:
            output = tool_output_result(result)
        except (ChatStreamArtifactContractError, TypeError, ValueError) as exc:
            raise LiveModelEvidenceError(
                f"Tool result {call['id']!r} failed application result validation."
            ) from exc
        if output.status == "success" and call["input"] is None:
            raise LiveModelEvidenceError(
                f"Successful tool call {call['id']!r} failed application argument validation."
            )
        call["status"] = output.status
        call["result_message_index"] = result_message_indexes[call["id"]]
    return calls, results


def _attempt_sequence(
    messages: Sequence[object],
    calls: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Return one sanitized event per canonical model round and tool event."""

    call_by_message: dict[int, list[Mapping[str, Any]]] = {}
    for call in calls:
        call_by_message.setdefault(int(call["message_index"]), []).append(call)
    sequence: list[dict[str, Any]] = []
    model_round = 0
    for message_index, message in enumerate(messages):
        if isinstance(message, AIMessage):
            model_round += 1
            sequence.append(
                {
                    "kind": "model_call",
                    "model_round": model_round,
                    "status": "success",
                }
            )
            for call in call_by_message.get(message_index, []):
                sequence.append(
                    {
                        "kind": "tool_call",
                        "checkpoint_message_index": message_index,
                        "tool_call_id": call["id"],
                        "tool_name": call["name"],
                        "arguments_valid": call["input"] is not None,
                    }
                )
            if not message.tool_calls and content_to_text(message.content).strip():
                sequence.append({"kind": "final_answer", "non_empty": True})
        elif isinstance(message, ToolMessage):
            sequence.append(
                {
                    "kind": "tool_result",
                    "checkpoint_message_index": message_index,
                    "tool_call_id": message.tool_call_id,
                    "status": message.status,
                }
            )
    return sequence


def _provider_retry_count(messages: Sequence[object]) -> int:
    """Sum valid optional retry counts without making diagnostics authoritative."""

    retry_count = 0
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        raw_count = message.response_metadata.get(PROVIDER_RETRY_COUNT_METADATA_KEY)
        if (
            isinstance(raw_count, int)
            and not isinstance(raw_count, bool)
            and raw_count >= 0
        ):
            retry_count += raw_count
    return retry_count


def _scenario_classification(
    calls: Sequence[Mapping[str, Any]],
    *,
    corrected: bool,
    provider_retry_count: int = 0,
) -> Literal["clean", "recovered"]:
    if (
        provider_retry_count > 0
        or corrected
        or any(call.get("status") == "error" for call in calls)
    ):
        return "recovered"
    return "clean"


def _persisted_correlations(
    document: MessagePartsDocumentV1,
    calls: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Correlate every checkpoint attempt with its canonical SQL projection."""

    tool_parts = [
        part
        for part in document.parts
        if isinstance(part, StoredToolOutputPart | StoredToolErrorPart)
    ]
    expected_ids = [str(call["id"]) for call in calls]
    actual_ids = [part.tool_call_id for part in tool_parts]
    if actual_ids != expected_ids:
        raise LiveModelEvidenceError(
            "Persisted tool parts do not preserve checkpoint call order and IDs."
        )
    data_parts_by_call: dict[str, list[object]] = {}
    for part in document.parts:
        data = getattr(part, "data", None)
        tool_call_id = getattr(data, "tool_call_id", None)
        if tool_call_id is None:
            continue
        if tool_call_id not in expected_ids:
            raise LiveModelEvidenceError(
                f"Persisted companion part {part.id!r} has no checkpoint tool call."
            )
        data_parts_by_call.setdefault(tool_call_id, []).append(part)

    correlations: list[dict[str, Any]] = []
    part_index_by_id = {
        part.id: part_index for part_index, part in enumerate(document.parts)
    }
    terminal_index_by_call: dict[str, int] = {}
    for call, part in zip(calls, tool_parts, strict=True):
        call_id = str(call["id"])
        known_tool = call["name"] in PDF_CHAT_TOOL_INPUT_TYPES
        expected_type = f"tool-{call['name']}" if known_tool else "tool-unavailable"
        expected_state = "failed" if call["status"] == "error" else "completed"
        if part.type != expected_type or part.state != expected_state:
            raise LiveModelEvidenceError(
                f"Persisted tool part {call_id!r} does not match checkpoint outcome."
            )
        companion_parts = data_parts_by_call.get(call_id, [])
        if call["status"] == "error" and companion_parts:
            raise LiveModelEvidenceError(
                f"Failed tool call {call_id!r} retained a successful companion artifact."
            )
        if (
            call["status"] == "success"
            and (
                call["name"] in {"search_external_sources", "search_arxiv"}
                or (
                    call["name"] == "read_source"
                    and isinstance(call.get("input"), Mapping)
                    and call["input"].get("source") != "project"
                )
            )
            and (
                len(companion_parts) != 1
                or not isinstance(
                    companion_parts[0], StoredExternalSourceToolResultPart
                )
            )
        ):
            raise LiveModelEvidenceError(
                f"Successful external tool call {call_id!r} lacks one persisted artifact."
            )
        terminal_index_by_call[call_id] = max(
            [
                part_index_by_id[part.id],
                *[part_index_by_id[item.id] for item in companion_parts],
            ]
        )
        correlations.append(
            {
                "tool_call_id": call_id,
                "tool_name": call["name"],
                "stream_tool_name": call["name"] if known_tool else "unavailable",
                "status": call["status"],
                "title": part.title,
                "tool_part_id": part.id,
                "companion_part_ids": [item.id for item in companion_parts],
            }
        )
    return correlations, terminal_index_by_call


def _require_persisted_final_answer(
    document: MessagePartsDocumentV1,
    *,
    qualifying_tool_call_ids: Sequence[str],
    terminal_index_by_call: Mapping[str, int],
) -> None:
    latest_qualifying_index = max(
        terminal_index_by_call[call_id] for call_id in qualifying_tool_call_ids
    )
    if not any(
        index > latest_qualifying_index
        and isinstance(part, StoredTextPart)
        and bool(part.text.strip())
        for index, part in enumerate(document.parts)
    ):
        raise LiveModelEvidenceError(
            "Persisted assistant has no non-empty final answer after qualifying tools."
        )


def _json_tool_content(result: ToolMessage) -> Mapping[str, Any]:
    if not isinstance(result.content, str):
        raise LiveModelEvidenceError(
            f"Tool result {result.tool_call_id!r} is not JSON text."
        )
    try:
        payload = json.loads(result.content)
    except ValueError as exc:
        raise LiveModelEvidenceError(
            f"Tool result {result.tool_call_id!r} contains malformed JSON."
        ) from exc
    if not isinstance(payload, Mapping):
        raise LiveModelEvidenceError(
            f"Tool result {result.tool_call_id!r} is not a JSON object."
        )
    return payload


def _require_final_answer_after_tools(messages: Sequence[object]) -> None:
    last_tool_index = max(
        index
        for index, message in enumerate(messages)
        if isinstance(message, ToolMessage)
    )
    final_index = next(
        (
            index
            for index in range(len(messages) - 1, last_tool_index, -1)
            if isinstance(messages[index], AIMessage)
            and not messages[index].tool_calls
            and content_to_text(messages[index].content).strip()
        ),
        None,
    )
    if final_index is None:
        raise LiveModelEvidenceError(
            "The model did not consume tool results before a non-empty final answer."
        )


def _require_sources_path(
    calls: Sequence[Mapping[str, Any]], results: Mapping[str, ToolMessage]
) -> tuple[list[str], str, bool]:
    corrected = False
    qualifying_search: Mapping[str, Any] | None = None
    saw_search = False
    for search in calls:
        if search.get("name") != "search_external_sources":
            continue
        saw_search = True
        tool_input = search.get("input")
        result = results[str(search["id"])]
        if (
            search.get("status") != "success"
            or not isinstance(tool_input, Mapping)
            or set(tool_input.get("sources", [])) != set(REQUIRED_LOCAL_SOURCES)
        ):
            corrected = True
            continue
        payload = _json_tool_content(result)
        groups = payload.get("sources")
        group_by_source = (
            {
                group.get("source"): group
                for group in groups
                if isinstance(group, Mapping)
            }
            if isinstance(groups, list)
            else {}
        )
        if all(
            isinstance(group_by_source.get(source), Mapping)
            and group_by_source[source].get("status") == "success"
            and isinstance(group_by_source[source].get("results"), list)
            and bool(group_by_source[source]["results"])
            for source in REQUIRED_LOCAL_SOURCES
        ):
            qualifying_search = search
            break
        corrected = True
    if qualifying_search is None:
        if not saw_search:
            raise LiveModelEvidenceError("search_external_sources was not called.")
        raise LiveModelEvidenceError(
            "No successful search_external_sources explicitly covered both nlab and stacks."
        )

    fetch_sources: list[str] = []
    for call in calls:
        if call.get("name") != "read_source" or call.get("status") != "success":
            continue
        artifact = results[str(call["id"])].artifact
        entries = artifact.get("entries") if isinstance(artifact, Mapping) else None
        if isinstance(entries, list):
            fetch_sources.extend(
                str(entry.get("source"))
                for entry in entries
                if isinstance(entry, Mapping)
                and entry.get("source") in REQUIRED_LOCAL_SOURCES
            )
    return sorted(set(fetch_sources)), str(qualifying_search["id"]), corrected


def _require_arxiv_path(
    calls: Sequence[Mapping[str, Any]], results: Mapping[str, ToolMessage]
) -> tuple[str, tuple[str, str], bool]:
    corrected = False
    saw_search = False
    for search_index, search in enumerate(calls):
        if search.get("name") != "search_arxiv":
            if (
                search.get("name") == "read_source"
                and isinstance(search.get("input"), Mapping)
                and search["input"].get("source") == "arxiv"
            ):
                corrected = True
            continue
        saw_search = True
        tool_input = search.get("input")
        query = tool_input.get("query") if isinstance(tool_input, Mapping) else None
        if (
            search.get("status") != "success"
            or not isinstance(query, str)
            or not query.strip()
        ):
            corrected = True
            continue
        search_payload = _json_tool_content(results[str(search["id"])])
        search_results = search_payload.get("results")
        matching_ids = {
            str(item["reference"])
            for item in search_results or []
            if isinstance(item, Mapping)
            and item.get("source") == "arxiv"
            and isinstance(item.get("title"), str)
            and bool(item["title"].strip())
            and isinstance(item.get("reference"), str)
            and bool(item["reference"].strip())
        }
        if not matching_ids:
            corrected = True
            continue
        search_result_index = int(search["result_message_index"])
        for read in calls[search_index + 1 :]:
            if read.get("name") != "read_source":
                continue
            # A call emitted in the same AI message as the search cannot have
            # consumed its result.  Tool-call list order is not model-round
            # causality: the successful search ToolMessage must already exist
            # before the later AIMessage that asks to read the returned ID.
            if search_result_index >= int(read["message_index"]):
                corrected = True
                continue
            read_input = read.get("input")
            read_id = (
                read_input.get("reference")
                if isinstance(read_input, Mapping)
                and read_input.get("source") == "arxiv"
                else None
            )
            if read.get("status") != "success" or read_id not in matching_ids:
                corrected = True
                continue
            read_payload = _json_tool_content(results[str(read["id"])])
            if (
                not isinstance(read_payload.get("text"), str)
                or not read_payload["text"].strip()
            ):
                corrected = True
                continue
            return (
                str(read_id),
                (str(search["id"]), str(read["id"])),
                corrected,
            )
        corrected = True
    if not saw_search:
        raise LiveModelEvidenceError("search_arxiv was not called.")
    raise LiveModelEvidenceError(
        "No successful search_arxiv was followed by read_source for its returned paper ID."
    )


async def verify_case(
    *,
    kind: CaseKind,
    thread_id: UUID,
    prompt: str,
    provider_slug: str,
    remote_model_id: str,
) -> dict[str, Any]:
    _require_guard()
    async with task_session_factory_context() as session_factory:
        async with session_factory() as session:
            history = await ChatRepository(session).read_canonical_history(thread_id)
            if history is None or len(history.messages) != 2:
                raise LiveModelEvidenceError(
                    "The fresh live case did not persist exactly one human/assistant turn."
                )
            human, assistant = history.messages
            if human.role.value != "human" or assistant.role.value != "ai":
                raise LiveModelEvidenceError("Canonical live-case roles are invalid.")
            if human.id is None or assistant.id is None:
                raise LiveModelEvidenceError(
                    "Canonical live-case message ID is missing."
                )
            persisted_parts = message_parts_from_storage(
                assistant.parts_json, message_id=assistant.id
            )

        settings = get_settings()
        async with (
            generate_checkpointer() as checkpointer,
            build_httpx_client(settings) as client,
        ):
            agent = create_pdf_chat_agent(
                checkpointer=checkpointer,
                session_factory=session_factory,
                settings=settings,
                embedding_runtime=EmbeddingModelCache(settings),
                arxiv_research_service=ArxivResearchService(
                    client,
                    request_gate=ArxivRequestGate(),
                    session_factory=session_factory,
                    metadata_max_bytes=settings.arxiv_metadata_max_bytes,
                ),
            )
            checkpoint_history = PdfChatCheckpointHistory(
                agent=agent, checkpointer=checkpointer
            )
            ref = await checkpoint_history.resolve_canonical_head(
                thread_id=thread_id, assistant_message=assistant
            )
            messages = await checkpoint_history.messages_for_checkpoint(
                thread_id=thread_id, ref=ref
            )
            route_refs = await checkpoint_history.model_execution_refs_for_checkpoint(
                thread_id=thread_id,
                ref=ref,
                human_message_id=human.id,
            )

    human_messages = [
        message for message in messages if isinstance(message, HumanMessage)
    ]
    if not human_messages or content_to_text(human_messages[-1].content) != prompt:
        raise LiveModelEvidenceError(
            "Checkpoint prompt does not match the exact test prompt."
        )
    if not route_refs or any(
        route.provider_slug != provider_slug or route.remote_model_id != remote_model_id
        for route in route_refs
    ):
        raise LiveModelEvidenceError(
            "Checkpoint model provenance does not match the selected live route."
        )

    calls, results = _tool_calls(messages)
    _require_final_answer_after_tools(messages)
    correlations, terminal_index_by_call = _persisted_correlations(
        persisted_parts, calls
    )
    model_call_count = sum(isinstance(message, AIMessage) for message in messages)
    if len(route_refs) != model_call_count:
        raise LiveModelEvidenceError(
            "Checkpoint model-call provenance is incomplete or duplicated."
        )
    attempts = _attempt_sequence(messages, calls)
    provider_retry_count = _provider_retry_count(messages)
    evidence: dict[str, Any] = {
        "status": "verified",
        "route": {"provider": provider_slug, "model": remote_model_id},
        "tool_calls": [
            {
                "id": call["id"],
                "name": call["name"],
                "status": call["status"],
                "call_message_index": call["message_index"],
                "result_message_index": call["result_message_index"],
            }
            for call in calls
        ],
        "model_call_count": model_call_count,
        "model_round_count": model_call_count,
        "provider_retry_count": provider_retry_count,
        "attempt_sequence": attempts,
        "persisted_correlations": correlations,
    }
    if kind == "sources":
        fetch_sources, search_id, corrected = _require_sources_path(calls, results)
        evidence["observed_fetch_sources"] = fetch_sources
        qualifying_ids = [search_id]
    else:
        arxiv_id, qualifying_ids, corrected = _require_arxiv_path(calls, results)
        evidence["read_arxiv_id"] = arxiv_id
        qualifying_ids = list(qualifying_ids)
    evidence["qualifying_tool_call_ids"] = qualifying_ids
    _require_persisted_final_answer(
        persisted_parts,
        qualifying_tool_call_ids=qualifying_ids,
        terminal_index_by_call=terminal_index_by_call,
    )
    evidence["classification"] = _scenario_classification(
        calls,
        corrected=corrected,
        provider_retry_count=provider_retry_count,
    )
    return evidence


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    preflight_parser = subcommands.add_parser("preflight")
    preflight_parser.add_argument("--api-origin", required=True)
    verify_parser = subcommands.add_parser("verify-case")
    verify_parser.add_argument("--kind", choices=("sources", "arxiv"), required=True)
    verify_parser.add_argument("--thread-id", type=UUID, required=True)
    verify_parser.add_argument("--prompt", required=True)
    verify_parser.add_argument("--provider", required=True)
    verify_parser.add_argument("--model", required=True)
    return parser


async def _run(argv: Sequence[str]) -> dict[str, Any]:
    args = _parser().parse_args(argv)
    if args.command == "preflight":
        return await preflight(args.api_origin)
    return await verify_case(
        kind=args.kind,
        thread_id=args.thread_id,
        prompt=args.prompt,
        provider_slug=args.provider,
        remote_model_id=args.model,
    )


def main(argv: Sequence[str] | None = None) -> int:
    try:
        result = asyncio.run(
            _run(tuple(argv) if argv is not None else tuple(sys.argv[1:]))
        )
    except LiveModelEvidenceError as exc:
        print(f"Live-model evidence failed: {exc}", file=sys.stderr)
        return 2
    except Exception:
        print(
            "Live-model evidence failed during a local boundary check; inspect the "
            "sanitized server logs for details.",
            file=sys.stderr,
        )
        return 2
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
