from __future__ import annotations

from doc_processing.references.results import UnresolvedReferenceRecord


def test_unresolved_reference_record_from_payload_projects_shared_values() -> None:
    statement = {
        "index": 7,
        "unmodeled_debug_field": {"ignored": True},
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

    assert record.index == 7
    assert record.raw == "Theorem 99"
    assert record.target == "99"
    assert record.resolution_method == "absolute_not_found"
    assert record.resolution_confidence == "low"
    assert record.candidate_resolutions is candidate_resolutions


def test_unresolved_reference_record_as_dict_uses_shared_fields_only() -> None:
    record = UnresolvedReferenceRecord(
        index=7,
        raw="Theorem 99",
        target="99",
        resolution_method="absolute_not_found",
        resolution_confidence="low",
        candidate_resolutions=[{"index": 2, "type": "Lemma"}],
    )

    assert record.as_dict() == {
        "index": 7,
        "raw": "Theorem 99",
        "target": "99",
        "resolution_method": "absolute_not_found",
        "resolution_confidence": "low",
        "candidate_resolutions": [{"index": 2, "type": "Lemma"}],
    }
