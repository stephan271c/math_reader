from __future__ import annotations

import hashlib

from core.digests import canonical_json_bytes, checksummed_output_bundle
from doc_processing.research_pipeline.s06_analysis.statement_verifier.engine import (
    EVIDENCE_V1_PAPER_INPUT_HASH_SCHEMA_VERSION,
    evidence_v1_paper_input_payload_v1,
    evidence_v1_paper_input_sha256_v1,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.evaluation_v1 import (
    EVALUATION_CORPUS_HASH_SCHEMA_VERSION,
    EvaluationPaper,
    evaluation_corpus_payload_v1,
    evaluation_corpus_sha256_v1,
    serialize_evaluation_corpus_v1,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.types import (
    Candidate,
    GoldStatement,
)


def _gold(index: int, text: str) -> GoldStatement:
    return GoldStatement(
        index=index,
        statement_type="theorem",
        content_raw=text,
        content_norm=text,
        tokens=frozenset(text.split()),
        norm_len=len(text),
        label=None,
        line_number=index,
        raw_statement_type="Theorem",
    )


def _candidate(index: int, text: str) -> Candidate:
    return Candidate(
        global_index=index,
        statement_type="theorem",
        statement_raw=text,
        statement_norm=text,
        tokens=frozenset(text.split()),
        norm_len=len(text),
        part_file="paper_part_001.json",
        part_number=1,
        index_in_part=index,
        raw_statement_type="Theorem",
    )


def test_paper_report_input_hash_is_owned_by_named_v1_serializer() -> None:
    gold = [_gold(4, "Every café is compact.")]
    candidates = [_candidate(8, "Every café is compact.")]
    payload = evidence_v1_paper_input_payload_v1(
        paper_id="paper-b",
        gold=gold,
        candidates=candidates,
    )

    assert EVIDENCE_V1_PAPER_INPUT_HASH_SCHEMA_VERSION.endswith("-v1")
    assert payload["candidates"] == [
        {
            "global_index": 8,
            "raw_statement_type": "Theorem",
            "statement_raw": "Every café is compact.",
            "part_file": "paper_part_001.json",
            "index_in_part": 8,
        }
    ]
    expected_bytes = (
        b'{"candidates":[{"global_index":8,"index_in_part":8,'
        b'"part_file":"paper_part_001.json","raw_statement_type":"Theorem",'
        b'"statement_raw":"Every caf\xc3\xa9 is compact."}],"gold":'
        b'[{"content_raw":"Every caf\xc3\xa9 is compact.","index":4,'
        b'"raw_statement_type":"Theorem"}],"paper_id":"paper-b"}'
    )
    assert canonical_json_bytes(payload, ensure_ascii=False) == expected_bytes
    assert (
        evidence_v1_paper_input_sha256_v1(
            paper_id="paper-b",
            gold=gold,
            candidates=candidates,
        )
        == "697b15ef3d8df5d72796c1a781b69510012b67e93a468bc266c64b5c8282c626"
    )


def test_evaluation_corpus_serializer_sorts_papers_and_keeps_its_own_shape() -> None:
    paper_b = EvaluationPaper(
        paper_id="paper-b",
        gold=[_gold(4, "B")],
        candidates=[_candidate(8, "B")],
        candidate_file_count=2,
        parse_warning_count=1,
    )
    paper_a = EvaluationPaper(
        paper_id="paper-a",
        gold=[_gold(1, "A")],
        candidates=[_candidate(3, "A")],
        candidate_file_count=1,
        parse_warning_count=0,
    )

    payload = evaluation_corpus_payload_v1([paper_b, paper_a])

    assert EVALUATION_CORPUS_HASH_SCHEMA_VERSION.endswith("-v1")
    assert [item["paper_id"] for item in payload] == ["paper-a", "paper-b"]
    assert payload[1]["candidates"][0]["part_number"] == 1
    assert evaluation_corpus_sha256_v1(
        [paper_b, paper_a]
    ) == evaluation_corpus_sha256_v1([paper_a, paper_b])
    assert serialize_evaluation_corpus_v1([paper_b, paper_a]) == canonical_json_bytes(
        payload, ensure_ascii=False
    )


def test_checksummed_output_bundle_indexes_only_payload_artifacts() -> None:
    bundle = checksummed_output_bundle({"b.txt": b"b", "a.txt": b"a"})

    assert list(bundle) == ["b.txt", "a.txt", "SHA256SUMS"]
    assert (
        bundle["SHA256SUMS"]
        == (
            f"{hashlib.sha256(b'a').hexdigest()}  a.txt\n"
            f"{hashlib.sha256(b'b').hexdigest()}  b.txt\n"
        ).encode()
    )
