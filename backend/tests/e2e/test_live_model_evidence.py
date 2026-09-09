from __future__ import annotations

import json

from langchain_core.messages import AIMessage, ToolMessage
import pytest

from app.chat.agent.provider_retry import PROVIDER_RETRY_COUNT_METADATA_KEY
from app.chat.message_parts_v1 import MessagePartsDocumentV1
from tests.e2e.live_model_evidence import (
    LiveModelEvidenceError,
    _attempt_sequence,
    _require_arxiv_path,
    _require_sources_path,
    _require_persisted_final_answer,
    _provider_retry_count,
    _scenario_classification,
    _persisted_correlations,
    _tool_calls,
)


pytestmark = [pytest.mark.domain, pytest.mark.fast]

SYNTHETIC_ARXIV_ID = "2012.40071v3"
UNRELATED_ARXIV_ID = "2011.39991v1"
ARXIV_TOPIC_QUERY = "graph theory"


def _successful_result(
    call_id: str,
    name: str,
    content: object,
    *,
    article_id: str = SYNTHETIC_ARXIV_ID,
) -> ToolMessage:
    return ToolMessage(
        content=json.dumps(content),
        name=name,
        tool_call_id=call_id,
        status="success",
        artifact=(
            {
                "kind": "external",
                "entries": [
                    {
                        "source": "arxiv",
                        "article_id": article_id,
                        "upstream_source_key": article_id,
                        "title": content["title"],
                        "canonical_url": f"https://arxiv.org/abs/{article_id}",
                        "section_label_or_tag": None,
                        "exact_model_visible_text": content["text"],
                        "canonical_text": content["text"],
                        "display_markdown": content["text"],
                        "result_kind": "fetch",
                        "renderer": "official",
                    }
                ],
            }
            if name == "read_source"
            else {"entries": []}
        ),
    )


def _failed_result(call_id: str, name: str) -> ToolMessage:
    return ToolMessage(
        content="temporarily unavailable",
        name=name,
        tool_call_id=call_id,
        status="error",
    )


def _call(call_id: str, name: str, args: object) -> dict[str, object]:
    return {"args": args, "id": call_id, "name": name, "type": "tool_call"}


def _sources_content(*, successful: bool = True) -> dict[str, object]:
    return {
        "sources": [
            {
                "results": (
                    [
                        {
                            "linked_articles": [],
                            "source": source,
                            "reference": f"article-{source}",
                            "source_ref": f"source-{source}",
                            "text": source,
                            "title": source,
                        }
                    ]
                    if successful
                    else []
                ),
                "source": source,
                "status": "success" if successful else "no_results",
            }
            for source in ("nlab", "stacks")
        ]
    }


def _search_arxiv_content(
    *,
    title: str = "A Completely Invented Paper Title",
    reference: str = SYNTHETIC_ARXIV_ID,
) -> dict[str, object]:
    return {
        "results": [
            {
                "abstract": "Invented objects satisfy an invented relation.",
                "authors": ["Example Author"],
                "categories": ["cs.DS"],
                "published": "2012-12-30",
                "title": title,
                "updated": "2013-01-02",
                "source": "arxiv",
                "reference": reference,
            }
        ]
    }


def _arxiv_read_content(
    *, title: str = "A Completely Invented Paper Title"
) -> dict[str, object]:
    return {
        "next_offset": None,
        "source": "arxiv",
        "text": "Every invented lantern has a synthetic blue edge.",
        "title": title,
    }


def test_sources_evidence_requires_validated_two_source_search() -> None:
    messages = (
        AIMessage(
            content="",
            tool_calls=[
                _call(
                    "search-1",
                    "search_external_sources",
                    {"query": "category theory", "sources": ["nlab", "stacks"]},
                )
            ],
        ),
        _successful_result("search-1", "search_external_sources", _sources_content()),
    )

    calls, results = _tool_calls(messages)

    assert _require_sources_path(calls, results) == ([], "search-1", False)


def test_unsuccessful_first_search_then_qualifying_search_is_recovered() -> None:
    args = {"query": "category theory", "sources": ["nlab", "stacks"]}
    messages = (
        AIMessage(
            content="",
            tool_calls=[_call("search-1", "search_external_sources", args)],
        ),
        _successful_result(
            "search-1", "search_external_sources", _sources_content(successful=False)
        ),
        AIMessage(
            content="",
            tool_calls=[_call("search-2", "search_external_sources", args)],
        ),
        _successful_result("search-2", "search_external_sources", _sources_content()),
    )

    calls, results = _tool_calls(messages)
    _, qualifying_id, corrected = _require_sources_path(calls, results)

    assert qualifying_id == "search-2"
    assert corrected is True
    assert _scenario_classification(calls, corrected=corrected) == "recovered"


def test_failed_tool_result_then_successful_retry_can_recover() -> None:
    args = {"query": "category theory", "sources": ["nlab", "stacks"]}
    messages = (
        AIMessage(
            content="",
            tool_calls=[_call("search-1", "search_external_sources", args)],
        ),
        _failed_result("search-1", "search_external_sources"),
        AIMessage(
            content="",
            tool_calls=[_call("search-2", "search_external_sources", args)],
        ),
        _successful_result("search-2", "search_external_sources", _sources_content()),
    )

    calls, results = _tool_calls(messages)
    _, qualifying_id, corrected = _require_sources_path(calls, results)

    assert qualifying_id == "search-2"
    assert corrected is True
    assert [call["status"] for call in calls] == ["error", "success"]
    assert _scenario_classification(calls, corrected=corrected) == "recovered"


def test_sources_evidence_rejects_implicit_source_defaults_without_retry() -> None:
    messages = (
        AIMessage(
            content="",
            tool_calls=[
                _call(
                    "search-1",
                    "search_external_sources",
                    {"query": "category theory"},
                )
            ],
        ),
        _successful_result(
            "search-1",
            "search_external_sources",
            {
                "sources": [
                    {
                        "results": [],
                        "source": "nlab",
                        "status": "no_results",
                    }
                ]
            },
        ),
    )
    calls, results = _tool_calls(messages)

    with pytest.raises(LiveModelEvidenceError, match="No successful.*both"):
        _require_sources_path(calls, results)


def test_arxiv_evidence_links_read_to_later_matching_search_result() -> None:
    messages = (
        AIMessage(
            content="",
            tool_calls=[
                _call(
                    "search-1",
                    "search_arxiv",
                    {"query": ARXIV_TOPIC_QUERY},
                )
            ],
        ),
        _successful_result("search-1", "search_arxiv", _search_arxiv_content()),
        AIMessage(
            content="",
            tool_calls=[
                _call(
                    "read-1",
                    "read_source",
                    {"source": "arxiv", "reference": SYNTHETIC_ARXIV_ID},
                )
            ],
        ),
        _successful_result("read-1", "read_source", _arxiv_read_content()),
    )

    calls, results = _tool_calls(messages)

    assert [
        (call["message_index"], call["result_message_index"]) for call in calls
    ] == [(0, 1), (2, 3)]
    assert _require_arxiv_path(calls, results) == (
        SYNTHETIC_ARXIV_ID,
        ("search-1", "read-1"),
        False,
    )


def test_arxiv_evidence_accepts_arbitrary_title_but_skips_unrelated_read() -> None:
    arbitrary_title = "An Unexpected Study of Invented Amber Shapes"
    messages = (
        AIMessage(
            content="",
            tool_calls=[
                _call("search-1", "search_arxiv", {"query": ARXIV_TOPIC_QUERY})
            ],
        ),
        _successful_result(
            "search-1",
            "search_arxiv",
            _search_arxiv_content(title=arbitrary_title),
        ),
        AIMessage(
            content="",
            tool_calls=[
                _call(
                    "read-unrelated",
                    "read_source",
                    {"source": "arxiv", "reference": UNRELATED_ARXIV_ID},
                )
            ],
        ),
        _successful_result(
            "read-unrelated",
            "read_source",
            _arxiv_read_content(title="A Different Invented Paper"),
            article_id=UNRELATED_ARXIV_ID,
        ),
        AIMessage(
            content="",
            tool_calls=[
                _call(
                    "read-matching",
                    "read_source",
                    {"source": "arxiv", "reference": SYNTHETIC_ARXIV_ID},
                )
            ],
        ),
        _successful_result(
            "read-matching",
            "read_source",
            _arxiv_read_content(title=arbitrary_title),
        ),
    )

    calls, results = _tool_calls(messages)

    assert _require_arxiv_path(calls, results) == (
        SYNTHETIC_ARXIV_ID,
        ("search-1", "read-matching"),
        True,
    )


def test_arxiv_read_before_search_does_not_satisfy_scenario() -> None:
    messages = (
        AIMessage(
            content="",
            tool_calls=[
                _call(
                    "read-early",
                    "read_source",
                    {"source": "arxiv", "reference": SYNTHETIC_ARXIV_ID},
                )
            ],
        ),
        _successful_result("read-early", "read_source", _arxiv_read_content()),
        AIMessage(
            content="",
            tool_calls=[
                _call(
                    "search-late",
                    "search_arxiv",
                    {"query": ARXIV_TOPIC_QUERY},
                )
            ],
        ),
        _successful_result("search-late", "search_arxiv", _search_arxiv_content()),
    )

    calls, results = _tool_calls(messages)

    with pytest.raises(LiveModelEvidenceError, match="followed by read_source"):
        _require_arxiv_path(calls, results)


def test_search_arxiv_and_read_in_same_ai_message_do_not_satisfy_scenario() -> None:
    messages = (
        AIMessage(
            content="",
            tool_calls=[
                _call(
                    "search-1",
                    "search_arxiv",
                    {"query": ARXIV_TOPIC_QUERY},
                ),
                _call(
                    "read-early",
                    "read_source",
                    {"source": "arxiv", "reference": SYNTHETIC_ARXIV_ID},
                ),
            ],
        ),
        _successful_result("search-1", "search_arxiv", _search_arxiv_content()),
        _successful_result("read-early", "read_source", _arxiv_read_content()),
    )

    calls, results = _tool_calls(messages)

    assert calls[0]["result_message_index"] > calls[1]["message_index"]
    with pytest.raises(LiveModelEvidenceError, match="followed by read_source"):
        _require_arxiv_path(calls, results)


@pytest.mark.parametrize("invalid_path", ["failed_search", "wrong_id", "failed_read"])
def test_arxiv_invalid_search_or_read_does_not_satisfy_scenario(
    invalid_path: str,
) -> None:
    read_id = UNRELATED_ARXIV_ID if invalid_path == "wrong_id" else SYNTHETIC_ARXIV_ID
    messages = (
        AIMessage(
            content="",
            tool_calls=[
                _call(
                    "search-1",
                    "search_arxiv",
                    {"query": ARXIV_TOPIC_QUERY},
                )
            ],
        ),
        (
            _failed_result("search-1", "search_arxiv")
            if invalid_path == "failed_search"
            else _successful_result("search-1", "search_arxiv", _search_arxiv_content())
        ),
        AIMessage(
            content="",
            tool_calls=[
                _call(
                    "read-1",
                    "read_source",
                    {"source": "arxiv", "reference": read_id},
                )
            ],
        ),
        (
            _failed_result("read-1", "read_source")
            if invalid_path == "failed_read"
            else _successful_result("read-1", "read_source", _arxiv_read_content())
        ),
    )

    calls, results = _tool_calls(messages)

    with pytest.raises(LiveModelEvidenceError, match="followed by read_source"):
        _require_arxiv_path(calls, results)


def test_arxiv_premature_read_can_recover_with_later_model_round() -> None:
    messages = (
        AIMessage(
            content="",
            tool_calls=[
                _call(
                    "search-1",
                    "search_arxiv",
                    {"query": ARXIV_TOPIC_QUERY},
                ),
                _call(
                    "read-premature",
                    "read_source",
                    {"source": "arxiv", "reference": SYNTHETIC_ARXIV_ID},
                ),
            ],
        ),
        _successful_result("search-1", "search_arxiv", _search_arxiv_content()),
        _successful_result("read-premature", "read_source", _arxiv_read_content()),
        AIMessage(
            content="",
            tool_calls=[
                _call(
                    "read-corrected",
                    "read_source",
                    {"source": "arxiv", "reference": SYNTHETIC_ARXIV_ID},
                )
            ],
        ),
        _successful_result("read-corrected", "read_source", _arxiv_read_content()),
    )

    calls, results = _tool_calls(messages)
    arxiv_id, qualifying_ids, corrected = _require_arxiv_path(calls, results)

    assert arxiv_id == SYNTHETIC_ARXIV_ID
    assert qualifying_ids == ("search-1", "read-corrected")
    assert corrected is True
    assert _scenario_classification(calls, corrected=corrected) == "recovered"


def test_repeated_calls_keep_unique_ids_results_and_ordered_attempts() -> None:
    args = {"query": "category theory", "sources": ["nlab", "stacks"]}
    messages = (
        AIMessage(
            content="",
            tool_calls=[
                _call("search-1", "search_external_sources", args),
                _call("search-2", "search_external_sources", args),
            ],
        ),
        _failed_result("search-1", "search_external_sources"),
        _successful_result("search-2", "search_external_sources", _sources_content()),
        AIMessage(content="final answer"),
    )

    calls, _ = _tool_calls(messages)
    sequence = _attempt_sequence(messages, calls)

    assert [call["id"] for call in calls] == ["search-1", "search-2"]
    assert [
        item["tool_call_id"]
        for item in sequence
        if item["kind"] in {"tool_call", "tool_result"}
    ] == ["search-1", "search-2", "search-1", "search-2"]
    assert [
        item["checkpoint_message_index"]
        for item in sequence
        if item["kind"] in {"tool_call", "tool_result"}
    ] == [0, 0, 1, 2]
    assert sequence[-1] == {"kind": "final_answer", "non_empty": True}


def test_duplicate_tool_call_id_is_rejected() -> None:
    args = {"query": "category theory", "sources": ["nlab", "stacks"]}
    messages = (
        AIMessage(
            content="",
            tool_calls=[
                _call("duplicate", "search_external_sources", args),
                _call("duplicate", "search_external_sources", args),
            ],
        ),
        _successful_result("duplicate", "search_external_sources", _sources_content()),
    )

    with pytest.raises(LiveModelEvidenceError, match="not unique"):
        _tool_calls(messages)


def test_provider_retries_remain_internal_to_one_logical_model_round() -> None:
    message = AIMessage(
        content="",
        response_metadata={PROVIDER_RETRY_COUNT_METADATA_KEY: 25},
        tool_calls=[
            _call(
                "search-1",
                "search_external_sources",
                {"query": "category theory", "sources": ["nlab", "stacks"]},
            )
        ],
    )
    messages = (
        message,
        _successful_result("search-1", "search_external_sources", _sources_content()),
    )
    calls, _ = _tool_calls(messages)
    sequence = _attempt_sequence(messages, calls)

    assert [item for item in sequence if item["kind"] == "model_call"] == [
        {"kind": "model_call", "model_round": 1, "status": "success"},
    ]
    assert _provider_retry_count(messages) == 25
    assert (
        _scenario_classification(calls, corrected=False, provider_retry_count=25)
        == "recovered"
    )


@pytest.mark.parametrize(
    "response_metadata",
    ({}, {PROVIDER_RETRY_COUNT_METADATA_KEY: "two"}),
)
def test_provider_retry_diagnostics_are_optional(
    response_metadata: dict[str, object],
) -> None:
    messages = (AIMessage(content="answer", response_metadata=response_metadata),)

    assert _attempt_sequence(messages, ()) == [
        {"kind": "model_call", "model_round": 1, "status": "success"},
        {"kind": "final_answer", "non_empty": True},
    ]
    assert _provider_retry_count(messages) == 0


def test_repeated_attempts_retain_persisted_ids_and_companion_correlations() -> None:
    args = {"query": "category theory", "sources": ["nlab", "stacks"]}
    messages = (
        AIMessage(
            content="",
            tool_calls=[_call("search-1", "search_external_sources", args)],
        ),
        _failed_result("search-1", "search_external_sources"),
        AIMessage(
            content="",
            tool_calls=[_call("search-2", "search_external_sources", args)],
        ),
        _successful_result("search-2", "search_external_sources", _sources_content()),
    )
    calls, _ = _tool_calls(messages)
    document = MessagePartsDocumentV1.model_validate(
        {
            "schema_version": 1,
            "parts": [
                {
                    "id": "part-tool-1",
                    "type": "tool-search_external_sources",
                    "tool_call_id": "search-1",
                    "title": "Searching external sources",
                    "input": {"summary": "nlab and stacks"},
                    "state": "failed",
                    "error_text": "Temporarily unavailable.",
                },
                {
                    "id": "part-tool-2",
                    "type": "tool-search_external_sources",
                    "tool_call_id": "search-2",
                    "title": "Searching external sources",
                    "input": {"summary": "nlab and stacks"},
                    "state": "completed",
                },
                {
                    "id": "part-artifact-2",
                    "type": "data-external-source-tool-result",
                    "data": {
                        "toolCallId": "search-2",
                        "result_kind": "search",
                        "entries": [],
                        "source_statuses": [],
                    },
                },
                {
                    "id": "part-final",
                    "type": "text",
                    "text": "Final sourced answer.",
                    "state": "completed",
                },
            ],
        }
    )

    correlations, terminal_indexes = _persisted_correlations(document, calls)

    assert [item["tool_call_id"] for item in correlations] == [
        "search-1",
        "search-2",
    ]
    assert correlations[0]["companion_part_ids"] == []
    assert correlations[1]["companion_part_ids"] == ["part-artifact-2"]
    _require_persisted_final_answer(
        document,
        qualifying_tool_call_ids=["search-2"],
        terminal_index_by_call=terminal_indexes,
    )
