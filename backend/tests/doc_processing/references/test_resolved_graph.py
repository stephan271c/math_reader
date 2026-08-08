from __future__ import annotations

from dataclasses import dataclass

import pytest

from doc_processing.references import resolved_graph
from doc_processing.references.identity import AbsoluteReferenceIdentity
from doc_processing.references.resolution_state import ReferenceResolutionState


@dataclass(frozen=True, slots=True)
class _StatementTargetEdge:
    mention_id: str
    target_final_index: int
    raw_tex: str
    target_type: str
    target_label: str | None
    target_display_number: str | None
    # Optional projection fields read by _statement_target_snapshot; mirror the
    # production StatementTargetEdge Protocol defaults so snapshot stays opt-in.
    target_source_environment: str | None = None
    target_source_title: str | None = None
    target_display_type: str | None = None
    target_type_mapping: str | None = None


def _edge(
    target_index: int,
    *,
    target_type: str = "theorem",
    mention_id: str | None = None,
) -> _StatementTargetEdge:
    return _StatementTargetEdge(
        mention_id=mention_id or f"mention-{target_index}",
        target_final_index=target_index,
        raw_tex=rf"\ref{{statement:{target_index}}}",
        target_type=target_type,
        target_label=f"statement:{target_index}",
        target_display_number=str(target_index + 1),
    )


def _statement(
    index: int,
    *,
    references: list[dict[str, object]] | None = None,
    statement_type: str | None = None,
) -> dict[str, object]:
    return {
        "type": statement_type or ("Theorem" if index == 0 else "Proposition"),
        "author_label": str(index + 1),
        "system_number": str(index + 1),
        "inferred": False,
        "statement": f"Statement {index}",
        "proof": None,
        "equations": [],
        "references": references or [],
        "index": index,
    }


def _correct_entry(
    source: resolved_graph.SourceReferenceEntries,
    entry: resolved_graph.ResolvedReferenceEntry,
    *,
    edge: _StatementTargetEdge,
    target_statement: dict[str, object],
) -> None:
    target_fact = resolved_graph.CanonicalStatementTarget.from_edge_and_statement(
        edge,
        target_statement,  # type: ignore[arg-type]
    )
    source.correct_to_statement(
        entry,
        edge=edge,
        target_fact=target_fact,
        method="tex_source_graph_override",
    )


def test_indexed_edge_lookup_does_not_inspect_unrelated_entry_identities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unrelated = [
        {
            "raw": f"Lemma unrelated-{index}",
            "target": f"unrelated-{index}",
            "kind": "absolute",
            "_parsed_type": "lemma",
            "_parsed_label": f"unrelated-{index}",
        }
        for index in range(100)
    ]
    graph = resolved_graph.ResolvedReferenceGraph.from_payloads(
        [
            _statement(0),
            _statement(1, references=unrelated),
            _statement(2),
        ]
    )
    source = graph.source(1)
    inspected_after_index_build: list[str] = []
    original_identity = resolved_graph.ResolvedReferenceEntry.identity.fget
    assert original_identity is not None

    def spy_identity(
        entry: resolved_graph.ResolvedReferenceEntry,
    ) -> AbsoluteReferenceIdentity | None:
        inspected_after_index_build.append(str(entry._owned_payload.get("raw")))
        return original_identity(entry)

    monkeypatch.setattr(
        resolved_graph.ResolvedReferenceEntry,
        "identity",
        property(spy_identity),
    )

    matches = source.identity_matches(
        target_type="theorem",
        locator_values=("statement:0",),
    )

    assert matches == ()
    assert all("unrelated" not in raw for raw in inspected_after_index_build)

    edge = _edge(0)
    appended = resolved_graph.ResolvedReferenceEntry.for_statement_target(
        edge=edge,
        target_statement=graph.statement(0),
        method="tex_source_graph",
    )
    source.append(appended)

    assert source.target_matches(0) == (appended,)
    assert source.mention_matches(edge.mention_id) == (appended,)


def test_reference_entry_has_no_independent_lifecycle_constructor() -> None:
    state = ReferenceResolutionState.from_payload({"resolved_index": 0})
    identity = AbsoluteReferenceIdentity("theorem", "1", "1")

    with pytest.raises(TypeError):
        resolved_graph.ResolvedReferenceEntry(  # type: ignore[call-arg]
            {"raw": "Equation (1)", "equation_reference": True},
            "merge_eligible",
            state,
            identity,
        )


def test_reference_entry_lifecycle_properties_cannot_be_reassigned() -> None:
    entry = resolved_graph.ResolvedReferenceEntry.from_payload(
        {"raw": "Theorem 1", "kind": "absolute", "target": "1"}
    )

    with pytest.raises(AttributeError):
        entry.classification = "equation"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        entry.state = None  # type: ignore[misc]
    with pytest.raises(AttributeError):
        entry.identity = None  # type: ignore[misc]


def test_payload_only_construction_derives_coherent_variants() -> None:
    citation = resolved_graph.ResolvedReferenceEntry.from_payload(
        {"raw": "[AB12]", "citation_items": ["AB12"], "resolved_index": 1}
    )
    equation = resolved_graph.ResolvedReferenceEntry.from_payload(
        {
            "raw": "Equation (1)",
            "equation_reference": True,
            "resolved_index": 1,
            "_parsed_type": "theorem",
            "_parsed_label": "1",
        }
    )
    eligible = resolved_graph.ResolvedReferenceEntry.from_payload(
        {"raw": "Theorem 1", "target": "1", "resolved_index": 1}
    )

    assert (citation.classification, citation.state, citation.identity) == (
        "citation",
        None,
        None,
    )
    assert equation.classification == "equation"
    assert equation.state is not None
    assert equation.identity is None
    assert eligible.classification == "merge_eligible"
    assert eligible.state is not None
    assert eligible.identity is not None


def test_reference_entry_classifications_parse_only_their_owned_facts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_calls: list[str] = []
    identity_calls: list[str] = []
    original_state = ReferenceResolutionState.from_payload
    original_identity = AbsoluteReferenceIdentity.from_reference_payload

    def spy_state(
        cls: type[ReferenceResolutionState], reference: dict[str, object]
    ) -> ReferenceResolutionState:
        del cls
        state_calls.append(str(reference.get("raw")))
        return original_state(reference)

    def spy_identity(
        cls: type[AbsoluteReferenceIdentity], reference: dict[str, object]
    ) -> AbsoluteReferenceIdentity:
        del cls
        identity_calls.append(str(reference.get("raw")))
        return original_identity(reference)

    monkeypatch.setattr(
        ReferenceResolutionState,
        "from_payload",
        classmethod(spy_state),
    )
    monkeypatch.setattr(
        AbsoluteReferenceIdentity,
        "from_reference_payload",
        classmethod(spy_identity),
    )
    citation = {
        "raw": "Theorem 1 in [AB12]",
        "kind": "semantic",
        "citation_reference": True,
        "citation_items": ["AB12"],
    }
    equation = {
        "raw": "Equation (1)",
        "kind": "absolute",
        "equation_reference": True,
        "equation_labels": ["1"],
    }
    eligible = {
        "raw": "Theorem 1",
        "kind": "absolute",
        "target": "1",
    }

    graph = resolved_graph.ResolvedReferenceGraph.from_payloads(
        [_statement(0, references=[citation, equation, eligible])]
    )
    published = graph.publish()

    assert state_calls == ["Equation (1)", "Theorem 1"]
    assert identity_calls == ["Theorem 1"]
    assert published[0]["references"][0] == citation


def test_equation_entry_rejects_statement_correction_before_mutation() -> None:
    payload = {
        "raw": "Equation (1)",
        "kind": "absolute",
        "equation_reference": True,
        "equation_labels": ["1"],
        "resolved_index": 2,
    }
    entry = resolved_graph.ResolvedReferenceEntry.from_payload(payload)
    source = resolved_graph.SourceReferenceEntries([entry])
    original_payload = dict(payload)
    original_state = entry.state

    with pytest.raises(ValueError, match="only merge-eligible"):
        _correct_entry(
            source,
            entry,
            edge=_edge(0),
            target_statement=_statement(0),
        )

    assert entry.payload == original_payload
    assert entry.classification == "equation"
    assert entry.state == original_state
    assert entry.identity is None


def test_merge_eligible_entry_corrects_and_retains_coupled_state() -> None:
    payload = {
        "raw": "Theorem 1",
        "kind": "absolute",
        "target": "1",
        "resolved_index": 2,
    }
    entry = resolved_graph.ResolvedReferenceEntry.from_payload(payload)
    source = resolved_graph.SourceReferenceEntries([entry])

    _correct_entry(
        source,
        entry,
        edge=_edge(3),
        target_statement=_statement(3, statement_type="Theorem"),
    )

    assert entry.classification == "merge_eligible"
    assert entry.payload["resolved_index"] == 3
    assert entry.payload["target"] == "4"
    assert entry.payload["_parsed_type"] == "theorem"
    assert entry.payload["_parsed_label"] == "statement:3"
    assert entry.state == ReferenceResolutionState.from_payload(entry.payload)
    assert entry.identity == AbsoluteReferenceIdentity.from_reference_payload(
        entry.payload
    )

    multi_payload = {
        "raw": "Theorem 3 or 4",
        "kind": "absolute",
        "target": "3",
        "resolved_index": 3,
        "resolved_indices": [3, 4],
    }
    retained_entry = resolved_graph.ResolvedReferenceEntry.from_payload(multi_payload)
    retained_source = resolved_graph.SourceReferenceEntries([retained_entry])
    retained_identity = retained_entry.identity

    retained_source.retain_indices(retained_entry, (4,))

    assert retained_entry.payload["resolved_index"] == 4
    assert "resolved_indices" not in retained_entry.payload
    assert retained_entry.state is not None
    assert retained_entry.state.indices == (4,)
    assert retained_entry.identity is retained_identity


def test_statement_target_disagreement_rejects_correction_atomically() -> None:
    entry = resolved_graph.ResolvedReferenceEntry.from_payload(
        {
            "raw": "Theorem 1",
            "kind": "absolute",
            "target": "1",
            "resolved_index": 2,
        }
    )
    source = resolved_graph.SourceReferenceEntries([entry])
    original_payload = entry.payload
    original_state = entry.state
    original_identity = entry.identity
    assert source.target_matches(2) == (entry,)

    with pytest.raises(
        resolved_graph.StatementTargetIdentityConflictError
    ) as error_info:
        _correct_entry(
            source,
            entry,
            edge=_edge(0),
            target_statement=_statement(0, statement_type="Proposition"),
        )

    assert error_info.value.fields == ("statement_type",)

    assert entry.payload == original_payload
    assert entry.state == original_state
    assert entry.identity is original_identity
    assert source.target_matches(2) == (entry,)
    assert source.target_matches(0) == ()


def test_statement_target_index_disagreement_rejects_correction_atomically() -> None:
    entry = resolved_graph.ResolvedReferenceEntry.from_payload(
        {"raw": "Theorem 1", "kind": "absolute", "target": "1"}
    )
    source = resolved_graph.SourceReferenceEntries([entry])
    original_payload = entry.payload

    with pytest.raises(ValueError, match="target index disagrees"):
        _correct_entry(
            source,
            entry,
            edge=_edge(0),
            target_statement=_statement(1, statement_type="Theorem"),
        )

    assert entry.payload == original_payload


def test_nested_state_and_payload_views_are_detached_from_entry() -> None:
    input_payload = {
        "raw": "Theorem 1",
        "kind": "absolute",
        "target": "1",
        "resolved_index": 2,
        "candidate_resolutions": [{"index": 2, "evidence": {"labels": ["1"]}}],
    }
    entry = resolved_graph.ResolvedReferenceEntry.from_payload(input_payload)

    input_payload["candidate_resolutions"][0]["index"] = 99
    state_view = entry.state
    assert state_view is not None
    state_view.candidate_resolutions[0]["evidence"]["labels"].append("changed")
    payload_view = entry.payload
    payload_view["candidate_resolutions"][0]["index"] = 88

    fresh_state = entry.state
    assert fresh_state is not None
    assert fresh_state.candidate_resolutions == (
        {"index": 2, "evidence": {"labels": ["1"]}},
    )
    assert entry.payload["candidate_resolutions"] == [
        {"index": 2, "evidence": {"labels": ["1"]}}
    ]


def test_retain_indices_does_not_alias_candidate_state_and_payload() -> None:
    entry = resolved_graph.ResolvedReferenceEntry.from_payload(
        {
            "raw": "Theorems 1 and 2",
            "kind": "absolute",
            "resolved_indices": [1, 2],
            "candidate_resolutions": [{"index": 2, "labels": ["2"]}],
        }
    )
    source = resolved_graph.SourceReferenceEntries([entry])

    source.retain_indices(entry, (2,))
    state_view = entry.state
    assert state_view is not None
    state_view.candidate_resolutions[0]["labels"].append("changed")

    assert entry.payload["candidate_resolutions"] == [{"index": 2, "labels": ["2"]}]


def test_exposed_payload_cannot_change_entry_classification() -> None:
    equation = resolved_graph.ResolvedReferenceEntry.from_payload(
        {
            "raw": "Equation (1)",
            "equation_reference": True,
            "equation_labels": ["1"],
        }
    )
    citation = resolved_graph.ResolvedReferenceEntry.from_payload(
        {
            "raw": "[AB12]",
            "citation_items": ["AB12"],
        }
    )

    equation_payload = equation.payload
    equation_payload["equation_reference"] = False
    citation_payload = citation.payload
    citation_payload["citation_items"].clear()

    assert equation.classification == "equation"
    assert equation.payload["equation_reference"] is True
    assert citation.classification == "citation"
    assert citation.payload["citation_items"] == ["AB12"]


def test_retaining_equation_indices_never_adds_statement_identity() -> None:
    entry = resolved_graph.ResolvedReferenceEntry.from_payload(
        {
            "raw": "Equations (1) and (2)",
            "equation_reference": True,
            "resolved_indices": [1, 2],
        }
    )
    source = resolved_graph.SourceReferenceEntries([entry])

    source.retain_indices(entry, (2,))

    assert entry.classification == "equation"
    assert entry.state is not None
    assert entry.state.indices == (2,)
    assert entry.identity is None
    assert entry.payload["resolved_index"] == 2


def test_failed_statement_correction_keeps_original_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entry = resolved_graph.ResolvedReferenceEntry.from_payload(
        {
            "raw": "Theorem 1",
            "kind": "absolute",
            "target": "1",
            "resolved_index": 2,
        }
    )
    source = resolved_graph.SourceReferenceEntries([entry])
    original_payload = entry.payload
    original_state = entry.state
    original_identity = entry.identity
    assert source.target_matches(2) == (entry,)

    def fail_payload_application(
        state: ReferenceResolutionState,
        payload: dict[str, object],
    ) -> None:
        del state
        payload["resolved_index"] = 999
        raise RuntimeError("simulated construction failure")

    monkeypatch.setattr(
        ReferenceResolutionState,
        "apply_to_payload",
        fail_payload_application,
    )

    with pytest.raises(RuntimeError, match="simulated construction failure"):
        _correct_entry(
            source,
            entry,
            edge=_edge(0),
            target_statement=_statement(0),
        )

    assert entry.payload == original_payload
    assert entry.state == original_state
    assert entry.identity is original_identity
    assert source.target_matches(2) == (entry,)
    assert source.target_matches(0) == ()


def test_canonical_correction_does_not_reparse_absolute_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entry = resolved_graph.ResolvedReferenceEntry.from_payload(
        {
            "raw": "Theorem 1",
            "kind": "absolute",
            "target": "1",
            "resolved_index": 2,
        }
    )
    source = resolved_graph.SourceReferenceEntries([entry])

    def unexpected_identity_reparse(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise AssertionError("canonical target facts already own the new identity")

    monkeypatch.setattr(
        AbsoluteReferenceIdentity,
        "from_parsed_payload",
        classmethod(unexpected_identity_reparse),
    )

    _correct_entry(
        source,
        entry,
        edge=_edge(0),
        target_statement=_statement(0),
    )

    assert entry.payload["resolved_index"] == 0
    assert entry.identity == AbsoluteReferenceIdentity("theorem", "statement:0", "1")


def test_correction_replaces_stale_identity_before_later_edge_matching() -> None:
    graph = resolved_graph.ResolvedReferenceGraph.from_payloads(
        [
            _statement(0),
            _statement(
                1,
                references=[
                    {
                        "raw": r"\ref{statement:2}",
                        "target": "statement:2",
                        "kind": "absolute",
                        "_parsed_type": "proposition",
                        "_parsed_label": "statement:2",
                        "tex_mention_id": "mention-first",
                        "resolved_index": 2,
                    }
                ],
            ),
            _statement(2),
        ]
    )
    source = graph.source(1)
    entry = source.entries[0]
    first_edge = _edge(0, mention_id="mention-first")

    _correct_entry(
        source,
        entry,
        edge=first_edge,
        target_statement=graph.statement(0),  # type: ignore[arg-type]
    )

    assert (
        source.identity_matches(
            target_type="proposition",
            locator_values=("statement:2",),
        )
        == ()
    )
    assert source.identity_matches(
        target_type="theorem",
        locator_values=("statement:0",),
    ) == (entry,)

    later_edge = _edge(
        2,
        target_type="proposition",
        mention_id="mention-second",
    )
    assert source.mention_matches(later_edge.mention_id) == ()
    assert source.target_matches(2) == ()
    appended = resolved_graph.ResolvedReferenceEntry.for_statement_target(
        edge=later_edge,
        target_statement=graph.statement(2),
        method="tex_source_graph",
    )
    source.append(appended)

    assert [
        reference["resolved_index"] for reference in graph.publish()[1]["references"]
    ] == [0, 2]


def test_source_indexes_follow_retain_correction_and_append_mutations() -> None:
    graph = resolved_graph.ResolvedReferenceGraph.from_payloads(
        [
            _statement(0),
            _statement(
                1,
                references=[
                    {
                        "raw": "Theorems 1 and 3",
                        "target": "1",
                        "kind": "absolute",
                        "_parsed_type": "theorem",
                        "_parsed_label": "1",
                        "resolved_indices": [0, 2],
                    }
                ],
            ),
            _statement(2),
        ]
    )
    source = graph.source(1)
    entry = source.entries[0]

    assert source.target_matches(0) == (entry,)
    assert source.target_matches(2) == (entry,)
    source.retain_indices(entry, (2,))
    assert source.target_matches(0) == ()
    assert source.target_matches(2) == (entry,)

    correction = _edge(0)
    _correct_entry(
        source,
        entry,
        edge=correction,
        target_statement=graph.statement(0),  # type: ignore[arg-type]
    )
    assert source.target_matches(2) == ()
    assert source.target_matches(0) == (entry,)
    assert source.mention_matches(correction.mention_id) == (entry,)

    appended_edge = _edge(2, target_type="proposition")
    appended = resolved_graph.ResolvedReferenceEntry.for_statement_target(
        edge=appended_edge,
        target_statement=graph.statement(2),
        method="tex_source_graph",
    )
    source.append(appended)
    assert source.target_matches(2) == (appended,)
    assert source.mention_matches(appended_edge.mention_id) == (appended,)


def test_unique_forward_cleanup_is_a_noop_for_canonical_owned_state() -> None:
    graph = resolved_graph.ResolvedReferenceGraph.from_payloads(
        [
            _statement(0),
            _statement(
                1,
                references=[
                    {
                        "raw": "Theorem 1",
                        "target": "1",
                        "kind": "absolute",
                        "resolved_index": 0,
                        "candidate_resolutions": [
                            {"index": 0, "evidence": {"labels": ["1"]}}
                        ],
                    }
                ],
            ),
            _statement(2),
        ]
    )
    entry = graph.source(1).entries[0]
    owned_payload = entry._owned_payload
    owned_state = entry._owned_state
    before = graph.publish()

    graph.retain_unique_forward_targets()

    assert entry._owned_payload is owned_payload
    assert entry._owned_state is owned_state
    assert graph.publish() == before


def test_unique_forward_cleanup_leaves_unaffected_sources_untouched() -> None:
    duplicate = {"raw": "Theorem 1 again", "kind": "absolute", "resolved_index": 0}
    graph = resolved_graph.ResolvedReferenceGraph.from_payloads(
        [
            _statement(0),
            _statement(
                1,
                references=[
                    {"raw": "Theorem 1", "kind": "absolute", "resolved_index": 0},
                    duplicate,
                ],
            ),
            _statement(
                2,
                references=[
                    {"raw": "Theorem 1", "kind": "absolute", "resolved_index": 0},
                    duplicate,
                ],
            ),
        ]
    )
    unaffected_entries = graph.source(2).entries

    graph.retain_unique_forward_targets(source_indices=(1,))

    published = graph.publish()
    assert len(published[1]["references"]) == 1
    assert len(published[2]["references"]) == 2
    assert graph.source(2).entries == unaffected_entries


def test_unique_forward_cleanup_rejects_unknown_sources_before_mutation() -> None:
    graph = resolved_graph.ResolvedReferenceGraph.from_payloads(
        [
            _statement(0),
            _statement(
                1,
                references=[
                    {"raw": "Theorem 1", "kind": "absolute", "resolved_index": 0},
                    {"raw": "again", "kind": "absolute", "resolved_index": 0},
                ],
            ),
        ]
    )
    baseline = graph.publish()

    with pytest.raises(ValueError, match="outside graph ownership"):
        graph.retain_unique_forward_targets(source_indices=(1, 99))

    assert graph.publish() == baseline


def test_duplicate_list_only_targets_are_deduplicated() -> None:
    first = {"raw": "Theorem 1", "kind": "absolute", "resolved_indices": [0]}
    second = {"raw": "again", "kind": "absolute", "resolved_indices": [0]}
    graph = resolved_graph.ResolvedReferenceGraph.from_payloads(
        [_statement(0), _statement(1, references=[first, second])]
    )

    graph.retain_unique_forward_targets()
    published = graph.publish()

    assert len(published[1]["references"]) == 1
    assert published[1]["references"][0]["resolved_index"] == 0


def test_mixed_scalar_and_list_only_targets_are_deduplicated() -> None:
    scalar = {"raw": "Theorem 1", "kind": "absolute", "resolved_index": 0}
    list_only = {"raw": "again", "kind": "absolute", "resolved_indices": [0]}
    graph = resolved_graph.ResolvedReferenceGraph.from_payloads(
        [_statement(0), _statement(1, references=[scalar, list_only])]
    )

    graph.retain_unique_forward_targets()
    published = graph.publish()

    assert published[1]["references"] == [scalar]


def test_final_cleanup_drops_noncitation_self_edge_but_preserves_citation() -> None:
    self_edge = {
        "raw": "Theorem 1",
        "kind": "absolute",
        "resolved_indices": [0],
    }
    citation_self_edge = {
        "raw": "Theorem 1 in [AB12]",
        "kind": "semantic",
        "citation_reference": True,
        "resolved_indices": [0],
    }
    graph = resolved_graph.ResolvedReferenceGraph.from_payloads(
        [_statement(0, references=[self_edge, citation_self_edge])]
    )

    graph.retain_unique_forward_targets()
    published = graph.publish()

    assert published[0]["references"] == [citation_self_edge]
    assert published[0]["used_by"] == []


def test_multi_target_cleanup_removes_only_self_and_rebuilds_remaining_reverse_link() -> (
    None
):
    reference = {
        "raw": "Theorems 1 and 2",
        "kind": "absolute",
        "resolved_indices": [0, 1],
    }
    graph = resolved_graph.ResolvedReferenceGraph.from_payloads(
        [_statement(0, references=[reference]), _statement(1)]
    )

    graph.retain_unique_forward_targets()
    published = graph.publish()

    references = published[0]["references"]
    assert len(references) == 1
    assert references[0]["resolved_index"] == 1
    assert "resolved_indices" not in references[0]
    assert published[1]["used_by"][0]["statement_index"] == 0


def test_overlapping_multi_target_references_dedupe_each_forward_target_once() -> None:
    multi = {
        "raw": "Theorems 2 and 3",
        "kind": "absolute",
        "resolved_indices": [1, 2],
    }
    duplicate = {
        "raw": "Theorem 3 again",
        "kind": "absolute",
        "resolved_indices": [2],
    }
    graph = resolved_graph.ResolvedReferenceGraph.from_payloads(
        [
            _statement(0),
            _statement(1),
            _statement(2),
            _statement(3, references=[multi, duplicate]),
        ]
    )

    graph.retain_unique_forward_targets()
    published = graph.publish()

    references = published[3]["references"]
    assert len(references) == 1
    assert references[0]["resolved_index"] == 1
    assert references[0]["resolved_indices"] == [1, 2]
    assert published[1]["used_by"][0]["statement_index"] == 3
    assert published[2]["used_by"][0]["statement_index"] == 3


def test_publish_rebuilds_reverse_links_once_from_final_entries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0
    published_index_keys: tuple[int, ...] | None = None
    original_attach = resolved_graph.attach_used_by_resolved_links

    def spy_attach(
        statements_by_index: object,
        entries_by_source: object,
    ) -> None:
        nonlocal calls, published_index_keys
        calls += 1
        assert isinstance(statements_by_index, dict)
        published_index_keys = tuple(statements_by_index)
        original_attach(  # type: ignore[arg-type]
            statements_by_index,
            entries_by_source,
        )

    monkeypatch.setattr(resolved_graph, "attach_used_by_resolved_links", spy_attach)
    graph = resolved_graph.ResolvedReferenceGraph.from_payloads(
        [
            _statement(0),
            _statement(
                1,
                references=[
                    {
                        "raw": "Theorem 1",
                        "kind": "absolute",
                        "resolved_index": 0,
                    }
                ],
            ),
        ]
    )

    published = graph.publish()

    assert calls == 1
    assert published_index_keys == (0, 1)
    assert published[0]["used_by"][0]["statement_index"] == 1


def test_from_payloads_indexes_once_and_publication_does_not_reindex(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0
    original_index = resolved_graph.statement_by_index

    def spy_index(statements: object) -> dict[int, object]:
        nonlocal calls
        calls += 1
        return original_index(statements)  # type: ignore[arg-type,return-value]

    monkeypatch.setattr(resolved_graph, "statement_by_index", spy_index)
    graph = resolved_graph.ResolvedReferenceGraph.from_payloads(
        [_statement(3), _statement(8)]
    )

    assert calls == 1
    assert graph.statement_count == 2
    assert graph.statement_indices == (3, 8)

    def reject_reindex(_statements: object) -> dict[int, object]:
        raise AssertionError("publication reindexed its detached statements")

    monkeypatch.setattr(resolved_graph, "statement_by_index", reject_reindex)

    assert [statement["index"] for statement in graph.publish()] == [3, 8]


def test_from_payloads_rejects_non_integer_statement_index_at_admission() -> None:
    statement = _statement(0)
    statement["index"] = True

    with pytest.raises(
        ValueError,
        match="resolver statement at position 0 is missing integer index",
    ):
        resolved_graph.ResolvedReferenceGraph.from_payloads([statement])


def test_from_payloads_rejects_duplicate_statement_index_at_admission() -> None:
    with pytest.raises(
        ValueError,
        match="resolver statement index 4 appears more than once",
    ):
        resolved_graph.ResolvedReferenceGraph.from_payloads(
            [_statement(4), _statement(4)]
        )


def test_final_publication_detaches_each_retained_payload_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload_reads: dict[int, int] = {}
    original_payload_getter = resolved_graph.ResolvedReferenceEntry.payload.fget
    assert original_payload_getter is not None

    def spy_payload(
        entry: resolved_graph.ResolvedReferenceEntry,
    ) -> dict[str, object]:
        entry_id = id(entry)
        payload_reads[entry_id] = payload_reads.get(entry_id, 0) + 1
        return original_payload_getter(entry)

    monkeypatch.setattr(
        resolved_graph.ResolvedReferenceEntry,
        "payload",
        property(spy_payload),
    )
    caller_owned_candidate = {"index": 1, "evidence": {"labels": ["2"]}}
    retained_multi = {
        "raw": "Theorems 1, 2, and 3",
        "kind": "absolute",
        "resolved_indices": [0, 1, 2],
        "candidate_resolutions": [caller_owned_candidate],
    }
    duplicate = {
        "raw": "Theorem 2 again",
        "kind": "absolute",
        "resolved_index": 1,
    }
    self_only = {
        "raw": "Theorem 3",
        "kind": "absolute",
        "resolved_index": 2,
    }
    citation = {
        "raw": "Theorem 1 in [AB12]",
        "kind": "semantic",
        "citation_reference": True,
        "citation_items": ["AB12"],
        "resolved_index": 0,
    }
    equation = {
        "raw": "Equation (4)",
        "kind": "absolute",
        "equation_reference": True,
        "equation_labels": ["4"],
    }
    graph = resolved_graph.ResolvedReferenceGraph.from_payloads(
        [
            _statement(0),
            _statement(1),
            _statement(
                2,
                references=[
                    retained_multi,
                    duplicate,
                    self_only,
                    citation,
                    equation,
                ],
            ),
        ]
    )

    graph.retain_unique_forward_targets()
    published_statements = graph.publish()

    published = published_statements[2]["references"]
    assert len(published) == 3
    assert sum(payload_reads.values()) == len(published)
    assert set(payload_reads.values()) == {1}
    assert published[0]["resolved_indices"] == [0, 1]
    assert published[0]["candidate_resolutions"] == [
        {"index": 1, "evidence": {"labels": ["2"]}}
    ]
    assert published_statements[0]["used_by"][0]["statement_index"] == 2
    assert published_statements[1]["used_by"][0]["statement_index"] == 2

    caller_owned_candidate["evidence"]["labels"].append("changed")
    assert published[0]["candidate_resolutions"] == [
        {"index": 1, "evidence": {"labels": ["2"]}}
    ]


def test_mutating_published_payload_cannot_change_retained_graph() -> None:
    graph = resolved_graph.ResolvedReferenceGraph.from_payloads(
        [
            _statement(0),
            _statement(
                1,
                references=[
                    {
                        "raw": "Theorem 1",
                        "target": "1",
                        "kind": "absolute",
                        "resolved_index": 0,
                        "candidate_resolutions": [
                            {"index": 0, "evidence": {"labels": ["1"]}}
                        ],
                    }
                ],
            ),
            _statement(2),
        ]
    )

    first = graph.publish()
    first_reference = first[1]["references"][0]
    first_reference["raw"] = "changed"
    first_reference["candidate_resolutions"][0]["evidence"]["labels"].append(  # type: ignore[index, union-attr]
        "changed"
    )
    first[0]["used_by"].clear()

    second = graph.publish()

    assert second[1]["references"][0]["raw"] == "Theorem 1"
    assert second[1]["references"][0]["candidate_resolutions"] == [
        {"index": 0, "evidence": {"labels": ["1"]}}
    ]
    assert second[0]["used_by"][0]["statement_index"] == 1
