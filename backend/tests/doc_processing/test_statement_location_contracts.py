from app.statement_index.location_evidence import (
    LocationEvidenceAtom,
    StatementLocationEvidence,
)
from doc_processing.extraction.location_evidence import (
    StatementLocationAtom,
    normalize_statement_location_atoms,
)
from doc_processing.statement_location_contracts import (
    location_atom_dedup_key,
    location_atom_document_order_key,
    location_atom_strength_key,
)
from doc_processing.text_spans import TextSpan


def test_location_atom_contract_exposes_only_shared_primitive_keys() -> None:
    assert location_atom_strength_key(canonical=True, method="exact_raw") < (
        location_atom_strength_key(canonical=True, method="aligned_two_sided")
    )
    assert location_atom_strength_key(canonical=True, method="weak_interval") < (
        location_atom_strength_key(canonical=False, method="exact_raw")
    )
    assert location_atom_dedup_key(source_kind="proof", start=10, end=20) == (
        "proof",
        10,
        20,
    )
    assert location_atom_document_order_key(
        source_kind="statement", start=20, end=30
    ) < location_atom_document_order_key(source_kind="proof", start=0, end=10)


def test_location_atom_consumers_keep_distinct_tiebreakers() -> None:
    extraction_earlier = StatementLocationAtom(
        source_kind="statement",
        span=TextSpan(10, 20),
        method="weak_interval",
        start_evidence="matched_interval",
        end_evidence="matched_interval",
        canonical=False,
        fragment_shape=None,
        source_order=0,
        tie_count=2,
    )
    extraction_safer = StatementLocationAtom(
        source_kind="statement",
        span=TextSpan(10, 20),
        method="weak_interval",
        start_evidence="matched_interval",
        end_evidence="matched_interval",
        canonical=False,
        fragment_shape=None,
        source_order=1,
        tie_count=1,
    )

    assert normalize_statement_location_atoms(
        (extraction_safer, extraction_earlier)
    ) == (extraction_earlier,)

    app_earlier = LocationEvidenceAtom(
        source_kind="statement",
        span=TextSpan(10, 20),
        method="weak_interval",
        start_evidence="matched_interval",
        end_evidence="matched_interval",
        source_order=0,
        tie_count=2,
    )
    app_safer = LocationEvidenceAtom(
        source_kind="statement",
        span=TextSpan(10, 20),
        method="weak_interval",
        start_evidence="matched_interval",
        end_evidence="matched_interval",
        source_order=1,
        tie_count=1,
        atomic_chunk_protection=True,
    )

    assert StatementLocationEvidence((app_earlier, app_safer)).atoms == (app_safer,)
