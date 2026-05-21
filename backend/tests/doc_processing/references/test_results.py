from __future__ import annotations

from doc_processing.references.results import (
    ReferenceResolutionResult,
    UnresolvedReferenceRecord,
)


def test_unresolved_reference_record_from_payload_preserves_legacy_values() -> None:
    statement = {
        "part_file": "paper_part_001.json",
        "part_statement_index": 3,
        "index": 7,
    }
    candidate_resolutions = [{"index": 2, "type": "Lemma"}]
    ref_copy = {
        "raw": "Theorem 99",
        "target": "99",
        "resolution_method": "absolute_not_found",
        "resolution_confidence": "low",
        "candidate_resolutions": candidate_resolutions,
    }

    record = UnresolvedReferenceRecord.from_payload(statement, ref_copy)

    assert record.part_file == "paper_part_001.json"
    assert record.part_statement_index == 3
    assert record.index == 7
    assert record.raw == "Theorem 99"
    assert record.target == "99"
    assert record.resolution_method == "absolute_not_found"
    assert record.resolution_confidence == "low"
    assert record.candidate_resolutions is candidate_resolutions


def test_unresolved_reference_record_as_dict_matches_legacy_shape() -> None:
    record = UnresolvedReferenceRecord(
        part_file="paper_part_001.json",
        part_statement_index=3,
        index=7,
        raw="Theorem 99",
        target="99",
        resolution_method="absolute_not_found",
        resolution_confidence="low",
        candidate_resolutions=[{"index": 2, "type": "Lemma"}],
    )

    assert record.as_dict() == {
        "part_file": "paper_part_001.json",
        "part_statement_index": 3,
        "index": 7,
        "raw": "Theorem 99",
        "target": "99",
        "resolution_method": "absolute_not_found",
        "resolution_confidence": "low",
        "candidate_resolutions": [{"index": 2, "type": "Lemma"}],
    }


def test_reference_resolution_result_stores_stats_and_typed_unresolved() -> None:
    stats = {"absolute_references_unresolved": 1}
    record = UnresolvedReferenceRecord(
        part_file="paper_part_001.json",
        part_statement_index=3,
        index=7,
        raw="Theorem 99",
        target="99",
        resolution_method="absolute_not_found",
        resolution_confidence="low",
        candidate_resolutions=None,
    )

    result = ReferenceResolutionResult(stats=stats, unresolved=[record])

    assert result.stats is stats
    assert result.unresolved == [record]
