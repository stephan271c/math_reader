from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from doc_processing.latex_utils.statements.normalization import (
    analyze_statement_text,
    normalize_statement_text,
)
from doc_processing.latex_utils.statements.types import (
    STATEMENT_ENVIRONMENTS,
    TYPE_ALIASES,
)
from doc_processing.matching.content import PreparedStatementContent
from doc_processing.matching.statement_identity import collect_statement_pair_evidence
from doc_processing.research_pipeline.s06_analysis.statement_verifier.engine import (
    verify_paper,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.evaluation_v2 import (
    EvaluationPaper,
    ReviewedPair,
    build_side_by_side_evaluation,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.types import (
    Candidate,
    GoldStatement,
    ThresholdConfig,
    canonicalize_type,
    classify_statement_type_agreement,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.v2 import (
    EVIDENCE_V2_BASELINE_PROFILE,
    EVIDENCE_V2_MARKDOWN_REPORT_NAME,
    EVIDENCE_V2_NORMALIZATION_PROFILE_ID,
    EVIDENCE_V2_REPORT_NAME,
    EVIDENCE_V2_SCHEMA_VERSION,
    EvidenceV2Settings,
    V2TokenEvidence,
    compare_paper_v2,
    compare_statement_pair_v2,
)


def _gold(
    index: int,
    text: str,
    *,
    statement_type: str = "theorem",
    raw_type: str | None = None,
) -> GoldStatement:
    normalized = normalize_statement_text(text)
    return GoldStatement(
        index=index,
        statement_type=statement_type,
        content_raw=text,
        content_norm=normalized,
        tokens=frozenset(normalized.split()),
        norm_len=len(normalized),
        label=None,
        line_number=index,
        raw_statement_type=raw_type if raw_type is not None else statement_type,
    )


def _candidate(
    global_index: int,
    text: str,
    *,
    statement_type: str = "theorem",
    raw_type: str | None = None,
    position: int | None = None,
) -> Candidate:
    normalized = normalize_statement_text(text)
    stable_position = global_index if position is None else position
    return Candidate(
        global_index=global_index,
        statement_type=statement_type,
        statement_raw=text,
        statement_norm=normalized,
        tokens=frozenset(normalized.split()),
        norm_len=len(normalized),
        part_file="paper_part_001.json",
        part_number=1,
        index_in_part=stable_position,
        raw_statement_type=raw_type if raw_type is not None else statement_type,
    )


def test_v2_normalized_exact_accepts_tex_unicode_aliases() -> None:
    evidence = compare_statement_pair_v2(
        _gold(1, r"For every $x \ge 0$, the value is finite."),
        _candidate(0, "For every x ≥ 0, the value is finite."),
    )

    assert evidence.tier == "exact"
    assert evidence.exact_safe is True
    assert evidence.normalized_equal is True
    assert evidence.reason == "normalized_exact_safe"
    payload = evidence.to_dict()
    assert "source_index" not in payload
    assert "candidate_global_index" not in payload
    assert "candidate_position" not in payload
    assert "normalization_profile_id" not in payload


def test_v2_multiset_counts_are_reconciled_and_consequences_are_derived() -> None:
    token_evidence = V2TokenEvidence(3, 2, 2)

    assert token_evidence.source_recall == pytest.approx(2 / 3)
    assert token_evidence.candidate_precision == 1.0
    with pytest.raises(ValueError, match="overlap"):
        V2TokenEvidence(1, 1, 2)


def test_v2_repeated_token_overlap_matches_shared_pair_evidence() -> None:
    source = _gold(1, "alpha alpha alpha beta")
    candidate = _candidate(0, "alpha alpha gamma")

    research = compare_statement_pair_v2(source, candidate)
    shared = collect_statement_pair_evidence(
        PreparedStatementContent.from_text(source.content_raw),
        PreparedStatementContent.from_text(candidate.statement_raw),
    )

    assert (
        research.token_evidence.multiset_overlap_count == shared.multiset_overlap_count
    )
    assert research.token_evidence.source_recall == shared.source_recall
    assert research.token_evidence.candidate_precision == shared.candidate_precision


def test_v2_command_safety_distinguishes_neutral_and_identity_bearing_loss() -> None:
    neutral = compare_statement_pair_v2(
        _gold(1, r"\text{Every} object has a unique identity."),
        _candidate(0, "Every object has a unique identity."),
    )
    conflicting = compare_statement_pair_v2(
        _gold(1, r"For all $\frac{n}{k}$ the bound holds."),
        _candidate(0, r"For all $\binom{n}{k}$ the bound holds."),
    )
    unknown = compare_statement_pair_v2(
        _gold(1, r"The structure $\Foo$ is undecidable."),
        _candidate(0, r"The structure $\Bar$ is undecidable."),
    )
    one_sided_unknown = compare_paper_v2(
        [_gold(1, r"The structure $\Foo$ is undecidable.")],
        [_candidate(0, "The structure is undecidable.")],
    )[0]

    assert neutral.tier == "exact"
    assert conflicting.exact_safe is False
    assert conflicting.conflicting_command_evidence is True
    assert conflicting.tier == "weak"
    assert unknown.conflicting_command_evidence is True
    assert unknown.tier == "weak"
    assert one_sided_unknown.accepted is False
    assert one_sided_unknown.identity == "weak"
    assert one_sided_unknown.completeness == "uncertain"
    assert one_sided_unknown.best_candidate is not None
    assert (
        one_sided_unknown.best_candidate.evidence.unresolved_unknown_command_difference
        is True
    )


def test_v2_type_agreement_is_independent_of_body_identity() -> None:
    source = _gold(1, "Every compact object is bounded.", raw_type="thm")
    candidates = [
        _candidate(0, source.content_raw, raw_type="thm", position=0),
        _candidate(1, source.content_raw, raw_type="theorem", position=1),
        _candidate(
            2,
            source.content_raw,
            statement_type="lemma",
            raw_type="lemma",
            position=2,
        ),
        _candidate(3, source.content_raw, raw_type="", position=3),
    ]

    agreements = [
        compare_paper_v2([source], [candidate])[0].type_agreement
        for candidate in candidates
    ]
    pair_agreements = [
        compare_statement_pair_v2(source, candidate).type_agreement
        for candidate in candidates
    ]

    assert agreements == ["exact", "alias_equivalent", "mismatch", "unavailable"]
    assert pair_agreements == agreements
    assert all(
        compare_paper_v2([source], [candidate])[0].identity == "exact"
        for candidate in candidates
    )


def test_verifier_canonicalizes_every_shared_statement_type_alias() -> None:
    for raw_type, canonical_type in TYPE_ALIASES.items():
        assert canonicalize_type(raw_type) == canonical_type

    assert canonicalize_type("  Unregistered-Type  ") == "unregistered-type"


def test_statement_body_analyzer_strips_every_canonical_numbered_heading() -> None:
    for statement_type in STATEMENT_ENVIRONMENTS:
        analyzed = analyze_statement_text(
            f"{statement_type.title()} 12.3 (Main case). Alpha beta follows."
        )
        assert analyzed.text == "alpha beta follows", statement_type


@pytest.mark.parametrize(
    ("source_type", "candidate_type", "expected"),
    [
        ("Theorem", " theorem ", "exact"),
        ("alg", "algorithm", "alias_equivalent"),
        ("unregistered", "unregistered", "exact"),
        ("unregistered", "other-unregistered", "mismatch"),
        ("", "theorem", "unavailable"),
        ("theorem", "", "unavailable"),
        ("theorem", "lemma", "mismatch"),
    ],
)
def test_statement_type_agreement_preserves_all_result_categories(
    source_type: str,
    candidate_type: str,
    expected: str,
) -> None:
    assert classify_statement_type_agreement(source_type, candidate_type) == expected


def test_shared_alias_agreement_is_identical_in_runtime_and_evaluation() -> None:
    representatives = [
        ("alg", "algorithm"),
        ("algo", "algorithm"),
        ("assump", "assumption"),
        ("conj", "conjecture"),
        ("coro", "corollary"),
        ("notn", "notation"),
        ("obs", "observation"),
        ("prob", "problem"),
    ]
    gold = [
        _gold(
            index,
            f"Unique statement body {index} concerns {canonical_type} objects.",
            statement_type=canonical_type,
            raw_type=alias,
        )
        for index, (alias, canonical_type) in enumerate(representatives, start=1)
    ]
    candidates = [
        _candidate(
            index - 1,
            source.content_raw,
            statement_type=canonical_type,
            raw_type=canonical_type,
        )
        for index, (source, (_alias, canonical_type)) in enumerate(
            zip(gold, representatives, strict=True),
            start=1,
        )
    ]

    runtime_matches = compare_paper_v2(gold, candidates)
    evaluation = build_side_by_side_evaluation(
        [EvaluationPaper("alias-paper", gold, candidates)],
        [
            ReviewedPair(
                f"alias-{index}",
                "alias-paper",
                index,
                index - 1,
                "correct_match",
            )
            for index in range(1, len(representatives) + 1)
        ],
    )

    assert {match.type_agreement for match in runtime_matches} == {"alias_equivalent"}
    assert evaluation["labeled_metrics"]["evidence-v2"]["type_agreement"]["counts"] == {
        "alias_equivalent": len(representatives)
    }


def test_v2_full_body_formatting_match_is_not_called_exact() -> None:
    [result] = compare_paper_v2(
        [_gold(1, "For every point x there exists exactly one point y with P x y.")],
        [
            _candidate(
                0,
                "For each point x there exists exactly one point y such that P x y.",
            )
        ],
    )

    assert result.accepted is True
    assert result.identity == "full_body"
    assert result.decision_status == "full_body_equivalent"
    assert result.best_candidate is not None
    assert result.best_candidate.evidence.exact_safe is False


def test_v2_reports_both_truncation_directions_and_boundaries() -> None:
    source_long = _gold(
        1,
        "Assume alpha beta gamma. Then delta epsilon zeta and eta theta follow.",
    )
    candidate_short = _candidate(0, "Then delta epsilon zeta and eta theta follow.")
    candidate_truncated = compare_paper_v2([source_long], [candidate_short])[0]

    source_short = _gold(1, "Then delta epsilon zeta and eta theta follow.")
    candidate_long = _candidate(
        0,
        "Assume alpha beta gamma. Then delta epsilon zeta and eta theta follow.",
    )
    source_truncated = compare_paper_v2([source_short], [candidate_long])[0]

    assert candidate_truncated.identity == "contained_or_truncated"
    assert candidate_truncated.accepted is False
    assert candidate_truncated.acceptance_reason == "unanchored_containment_diagnostic"
    assert candidate_truncated.completeness == "candidate_truncated"
    assert candidate_truncated.best_candidate is not None
    assert (
        candidate_truncated.best_candidate.evidence.containment_direction
        == "source_contains_candidate"
    )
    assert source_truncated.identity == "contained_or_truncated"
    assert source_truncated.completeness == "source_truncated"


@pytest.mark.parametrize(
    ("short_body", "boundary_field"),
    [
        ("Alpha beta gamma implies delta.", "shared_prefix_token_count"),
        ("delta epsilon zeta eta follow.", "shared_suffix_token_count"),
    ],
)
def test_v2_truncation_axes_cover_leading_and_trailing_boundaries(
    short_body: str,
    boundary_field: str,
) -> None:
    long_body = "Alpha beta gamma implies delta epsilon zeta eta follow."

    candidate_truncated = compare_paper_v2(
        [_gold(1, long_body)],
        [_candidate(0, short_body)],
    )[0]
    source_truncated = compare_paper_v2(
        [_gold(1, short_body)],
        [_candidate(0, long_body)],
    )[0]

    assert candidate_truncated.completeness == "candidate_truncated"
    assert source_truncated.completeness == "source_truncated"
    assert candidate_truncated.best_candidate is not None
    assert getattr(candidate_truncated.best_candidate.evidence, boundary_field) > 0


def test_v2_accepts_containment_only_between_full_body_anchors() -> None:
    gold = [
        _gold(1, "First exact anchor has unique alpha content."),
        _gold(
            2,
            "Middle statement begins here and includes a trailing condition omega.",
        ),
        _gold(3, "Last exact anchor has unique beta content."),
    ]
    candidates = [
        _candidate(10, gold[0].content_raw, position=0),
        _candidate(11, "Middle statement begins here", position=1),
        _candidate(12, gold[2].content_raw, position=2),
    ]

    results = compare_paper_v2(
        gold,
        candidates,
        profile=replace(
            EVIDENCE_V2_BASELINE_PROFILE,
            settings=EvidenceV2Settings(accept_containment_between_full_anchors=True),
            reorder_recovery_enabled=False,
        ),
    )

    middle = results[1]
    assert middle.identity == "contained_or_truncated"
    assert middle.accepted is True
    assert middle.recovery_phase == "primary_monotonic"


def test_v2_full_body_solution_beats_earlier_contained_candidate() -> None:
    source = _gold(
        1,
        "For every alpha beta gamma the complete conclusion delta epsilon holds.",
    )
    contained = _candidate(
        0,
        "For every alpha beta gamma",
        position=0,
    )
    full = _candidate(
        1,
        "For every alpha beta gamma the complete conclusion delta epsilon holds.",
        position=1,
    )

    [result] = compare_paper_v2([source], [contained, full])

    assert result.identity == "exact"
    assert result.best_candidate is not None
    assert result.best_candidate.global_index == 1
    assert result.alternatives[0].global_index == 0
    assert result.alternatives[0].evidence.tier == "contained"


def test_v2_global_monotonic_alignment_resolves_repeated_near_duplicates() -> None:
    gold = [
        _gold(1, "The first repeated statement has conclusion alpha."),
        _gold(2, "The second repeated statement has conclusion beta."),
    ]
    candidates = [
        _candidate(
            10, "The first repeated statement has conclusion alpha.", position=0
        ),
        _candidate(
            11, "The second repeated statement has conclusion beta.", position=1
        ),
    ]

    results = compare_paper_v2(
        gold,
        candidates,
        profile=replace(
            EVIDENCE_V2_BASELINE_PROFILE,
            reorder_recovery_enabled=False,
        ),
    )

    assert [
        item.best_candidate.global_index for item in results if item.best_candidate
    ] == [
        10,
        11,
    ]
    assert all(item.recovery_phase == "primary_monotonic" for item in results)


def test_v2_reorder_recovery_uses_same_evidence_and_is_explicit() -> None:
    gold = [
        _gold(1, "Statement alpha has a unique complete body."),
        _gold(2, "Statement beta has another unique complete body."),
    ]
    candidates = [
        _candidate(20, gold[1].content_raw, position=0),
        _candidate(21, gold[0].content_raw, position=1),
    ]

    results = compare_paper_v2(
        gold,
        candidates,
        profile=replace(
            EVIDENCE_V2_BASELINE_PROFILE,
            reorder_recovery_enabled=True,
        ),
    )

    assert {item.recovery_phase for item in results} == {
        "primary_monotonic",
        "reorder_recovery",
    }
    recovered = next(
        item for item in results if item.recovery_phase == "reorder_recovery"
    )
    assert recovered.decision_status == "recovered_reordered"
    assert recovered.identity == "exact"


def test_compare_paper_v2_rejects_an_independent_reorder_override() -> None:
    with pytest.raises(TypeError, match="reorder_recovery_enabled"):
        compare_paper_v2(  # type: ignore[call-arg]
            [],
            [],
            profile=EVIDENCE_V2_BASELINE_PROFILE,
            reorder_recovery_enabled=False,
        )


def test_v2_unaccepted_containment_cannot_block_exact_reorder_recovery() -> None:
    gold = [
        _gold(1, "Statement alpha has complete unique content omega."),
        _gold(2, "Statement beta has complete unique content sigma."),
    ]
    candidates = [
        _candidate(10, "Statement alpha has complete", position=0),
        _candidate(11, gold[1].content_raw, position=1),
        _candidate(12, gold[0].content_raw, position=2),
    ]

    results = compare_paper_v2(gold, candidates)

    assert results[0].accepted is True
    assert results[0].identity == "exact"
    assert results[0].recovery_phase == "reorder_recovery"
    assert results[0].best_candidate is not None
    assert results[0].best_candidate.global_index == 12
    assert results[1].best_candidate is not None
    assert results[1].best_candidate.global_index == 11


def test_v2_exact_tie_is_ambiguous_and_retains_bounded_alternatives() -> None:
    source = _gold(1, "A repeated exact statement body appears here.")
    candidates = [
        _candidate(index, source.content_raw, position=index) for index in range(8)
    ]

    [result] = compare_paper_v2(
        [source],
        candidates,
        settings=EvidenceV2Settings(alternative_limit=3),
    )

    assert result.accepted is False
    assert result.decision_status == "ambiguous"
    assert result.acceptance_reason == "equal_identity_evidence_candidates"
    assert result.best_candidate is not None
    assert len(result.alternatives) == 3
    with pytest.raises(ValueError, match="confirmed identity"):
        replace(result, identity_confirmed=True, identity_selected=False)


def test_v2_equal_full_body_evidence_is_ambiguous() -> None:
    source = _gold(
        1,
        "For every compact alpha object there is one finite beta cover.",
    )
    tied_text = "For each compact alpha object there is one finite beta cover."

    [result] = compare_paper_v2(
        [source],
        [
            _candidate(2, tied_text, position=0),
            _candidate(3, tied_text, position=1),
        ],
    )

    assert result.accepted is False
    assert result.decision_status == "ambiguous"
    assert result.acceptance_reason == "equal_identity_evidence_candidates"
    assert result.best_candidate is not None
    assert result.best_candidate.evidence.tier == "full_body"


def test_v2_unmatched_row_keeps_best_candidate_and_permutation_is_stable() -> None:
    source = _gold(1, "A source statement about compact alpha spaces.")
    candidates = [
        _candidate(3, "A weak statement about alpha.", position=1),
        _candidate(7, "Entirely unrelated beta material.", position=0),
    ]

    [forward] = compare_paper_v2([source], candidates)
    [reverse] = compare_paper_v2([source], list(reversed(candidates)))

    assert forward.accepted is False
    assert forward.identity == "weak"
    assert forward.best_candidate is not None
    assert forward.best_candidate.global_index == reverse.best_candidate.global_index
    assert [item.global_index for item in forward.alternatives] == [
        item.global_index for item in reverse.alternatives
    ]


def _write_engine_fixture(
    root: Path,
    *,
    paper_id: str = "9999.1387",
    gold_type: str = "theorem",
    candidate_type: str = "proposition",
) -> tuple[Path, Path]:
    data_dir = root / "data" / "1-100" / paper_id
    model_dir = root / "processed_output" / "1-100" / paper_id / "llm_output" / "GLM-5"
    data_dir.mkdir(parents=True)
    model_dir.mkdir(parents=True)
    text = "Every compact alpha space has a unique finite beta cover."
    statements_path = data_dir / "statements.json"
    statements_path.write_text(
        json.dumps(
            {
                "paper_id": paper_id,
                "statements": [
                    {
                        "type": gold_type,
                        "statement": text,
                        "line_number": 7,
                        "references": [],
                    }
                ],
                "ref_objects": [],
            }
        ),
        encoding="utf-8",
    )
    part_name = f"{paper_id}_part_001.json"
    (model_dir / part_name).write_text(
        json.dumps(
            {
                "response": [{"type": candidate_type, "statement": text}],
                "reasoning": [],
            }
        ),
        encoding="utf-8",
    )
    (model_dir / "resolved_statements.json").write_text(
        json.dumps(
            {
                "statements": [
                    {
                        "index": 0,
                        "part_file": part_name,
                        "part_statement_index": 0,
                        "references": [],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return statements_path, model_dir


def _write_reordered_engine_fixture(
    root: Path,
    *,
    paper_id: str,
) -> tuple[Path, Path, list[GoldStatement], list[Candidate]]:
    data_dir = root / "data" / "1-100" / paper_id
    model_dir = root / "processed_output" / "1-100" / paper_id / "llm_output" / "GLM-5"
    data_dir.mkdir(parents=True)
    model_dir.mkdir(parents=True)
    first = "Statement alpha has a unique complete body."
    second = "Statement beta has another unique complete body."
    statements_path = data_dir / "statements.json"
    statements_path.write_text(
        json.dumps(
            {
                "paper_id": paper_id,
                "statements": [
                    {"type": "theorem", "statement": first, "references": []},
                    {"type": "theorem", "statement": second, "references": []},
                ],
                "ref_objects": [],
            }
        ),
        encoding="utf-8",
    )
    (model_dir / f"{paper_id}_part_001.json").write_text(
        json.dumps(
            {
                "response": [
                    {"type": "theorem", "statement": second},
                    {"type": "theorem", "statement": first},
                ],
                "reasoning": [],
            }
        ),
        encoding="utf-8",
    )
    return (
        statements_path,
        model_dir,
        [_gold(1, first), _gold(2, second)],
        [_candidate(0, second, position=0), _candidate(1, first, position=1)],
    )


def test_v2_engine_uses_one_effective_profile_for_behavior_and_identity(
    tmp_path: Path,
) -> None:
    disabled_profile = replace(
        EVIDENCE_V2_BASELINE_PROFILE,
        reorder_recovery_enabled=False,
    )
    enabled_profile = replace(
        disabled_profile,
        reorder_recovery_enabled=True,
    )
    assert disabled_profile.semantic_hash != enabled_profile.semantic_hash

    disabled_root = tmp_path / "disabled"
    statements_path, model_dir, gold, candidates = _write_reordered_engine_fixture(
        disabled_root,
        paper_id="9999.1412",
    )
    disabled_report = verify_paper(
        paper_id="9999.1412",
        statements_path=statements_path,
        processed_dir=disabled_root / "processed_output",
        cfg=ThresholdConfig.from_preset("balanced"),
        lookahead=120,
        report_name=None,
        reorder_recovery=False,
        model="GLM-5",
        policy="evidence-v2",
    )

    assert disabled_report["policy_id"] == EVIDENCE_V2_BASELINE_PROFILE.profile_id
    assert disabled_report["config"]["reorder_recovery"]["enabled"] is False
    assert disabled_report["config"]["semantic_sha256"] == (
        disabled_profile.semantic_hash
    )
    assert all(
        match["recovery_phase"] != "reorder_recovery"
        for match in disabled_report["matches"]
    )
    markdown = (model_dir / EVIDENCE_V2_MARKDOWN_REPORT_NAME).read_text(
        encoding="utf-8"
    )
    assert f"Policy semantic hash: `{disabled_profile.semantic_hash}`" in markdown
    assert "Reorder recovery: disabled" in markdown

    evaluation = build_side_by_side_evaluation(
        [EvaluationPaper("9999.1412", gold, candidates)],
        [
            ReviewedPair("alpha", "9999.1412", 1, 1, "correct_match"),
            ReviewedPair("beta", "9999.1412", 2, 0, "correct_match"),
        ],
        v2_profile=disabled_profile,
    )
    assert (
        evaluation["policy_configurations"][disabled_profile.profile_id][
            "semantic_sha256"
        ]
        == disabled_profile.semantic_hash
    )
    assert (
        evaluation["operating_rates"][disabled_profile.profile_id][
            "reorder_recovery_count"
        ]
        == 0
    )

    enabled_root = tmp_path / "enabled"
    enabled_statements_path, _, _, _ = _write_reordered_engine_fixture(
        enabled_root,
        paper_id="9999.1413",
    )
    enabled_report = verify_paper(
        paper_id="9999.1413",
        statements_path=enabled_statements_path,
        processed_dir=enabled_root / "processed_output",
        cfg=ThresholdConfig.from_preset("balanced"),
        lookahead=120,
        report_name=None,
        reorder_recovery=True,
        model="GLM-5",
        policy="evidence-v2",
    )
    assert enabled_report["config"]["reorder_recovery"]["enabled"] is True
    assert enabled_report["config"]["semantic_sha256"] == enabled_profile.semantic_hash
    assert any(
        match["recovery_phase"] == "reorder_recovery"
        for match in enabled_report["matches"]
    )


def test_v2_engine_writes_distinct_versioned_report_with_provenance(
    tmp_path: Path,
) -> None:
    statements_path, model_dir = _write_engine_fixture(tmp_path)

    report = verify_paper(
        paper_id="9999.1387",
        statements_path=statements_path,
        processed_dir=tmp_path / "processed_output",
        cfg=ThresholdConfig.from_preset("balanced"),
        lookahead=120,
        report_name=None,
        model="GLM-5",
        policy="evidence-v2",
        reference_analysis=True,
    )

    assert report["schema_version"] == EVIDENCE_V2_SCHEMA_VERSION
    assert report["policy_id"] == "evidence-v2"
    assert report["normalization_profile_id"] == EVIDENCE_V2_NORMALIZATION_PROFILE_ID
    assert report["config"]["primary_assignment"]["method"] == (
        "global_monotonic_dynamic_program"
    )
    assert report["input_provenance"]["model"] == "GLM-5"
    assert report["matches"][0]["identity"] == "exact"
    assert report["matches"][0]["type_agreement"] == "mismatch"
    assert report["matches"][0]["reference_comparison"]["status"] == "ok"
    assert (model_dir / EVIDENCE_V2_REPORT_NAME).exists()
    markdown_path = model_dir / EVIDENCE_V2_MARKDOWN_REPORT_NAME
    assert report["markdown_report_path"] == str(markdown_path)
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "Identity | Completeness | Type agreement" in markdown
    assert "Token evidence:" in markdown
    assert "Alternatives:" in markdown
    assert not (model_dir / "verification_report.json").exists()


def test_v2_engine_rejects_legacy_report_filename(tmp_path: Path) -> None:
    statements_path, model_dir = _write_engine_fixture(tmp_path)

    with pytest.raises(ValueError, match="distinct report filename"):
        verify_paper(
            paper_id="9999.1387",
            statements_path=statements_path,
            processed_dir=tmp_path / "processed_output",
            cfg=ThresholdConfig.from_preset("balanced"),
            lookahead=120,
            report_name="verification_report.json",
            model="GLM-5",
            policy="evidence-v2",
        )


def test_v2_engine_rejects_unknown_policy_before_input_io(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown verifier policy"):
        verify_paper(
            paper_id="missing",
            statements_path=tmp_path / "missing-statements.json",
            processed_dir=tmp_path / "missing-processed",
            cfg=ThresholdConfig.from_preset("balanced"),
            lookahead=120,
            report_name=None,
            policy="unknown",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("report_name", "message"),
    [
        ("./verification_report.json", "without path separators"),
        ("../verification_report.evidence-v2.json", "without path separators"),
        ("custom.json", "must end in"),
    ],
)
def test_v2_engine_rejects_unsafe_or_unversioned_report_names(
    tmp_path: Path,
    report_name: str,
    message: str,
) -> None:
    statements_path, model_dir = _write_engine_fixture(tmp_path)

    with pytest.raises(ValueError, match=message):
        verify_paper(
            paper_id="9999.1387",
            statements_path=statements_path,
            processed_dir=tmp_path / "processed_output",
            cfg=ThresholdConfig.from_preset("balanced"),
            lookahead=120,
            report_name=report_name,
            model="GLM-5",
            policy="evidence-v2",
        )

    assert not (model_dir / "verification_report.json").exists()


def test_legacy_2026_report_contract_remains_unversioned_and_stable(
    tmp_path: Path,
) -> None:
    statements_path, model_dir = _write_engine_fixture(
        tmp_path,
        gold_type="theorem",
        candidate_type="theorem",
    )

    report = verify_paper(
        paper_id="9999.1387",
        statements_path=statements_path,
        processed_dir=tmp_path / "processed_output",
        cfg=ThresholdConfig.from_preset("balanced"),
        lookahead=120,
        report_name=None,
        model="GLM-5",
        policy="legacy-2026",
    )

    report["report_path"] = "<REPORT_PATH>"
    golden_path = Path(__file__).with_name("legacy_2026_report_golden.json")
    expected = json.loads(golden_path.read_text(encoding="utf-8"))
    assert report == expected
    written_path = model_dir / "verification_report.json"
    written = json.loads(written_path.read_text(encoding="utf-8"))
    written["report_path"] = "<REPORT_PATH>"
    assert written == expected


def test_v2_side_by_side_evaluation_separates_labels_from_unlabeled_axes() -> None:
    gold = [
        _gold(1, "Every compact alpha space has a finite beta cover."),
        _gold(2, "No candidate should match this unique gamma statement."),
    ]
    candidates = [
        _candidate(
            0,
            gold[0].content_raw,
            statement_type="lemma",
            raw_type="lemma",
            position=0,
        ),
        _candidate(1, "Unrelated delta material appears here.", position=1),
    ]
    report = build_side_by_side_evaluation(
        [EvaluationPaper(paper_id="paper", gold=gold, candidates=candidates)],
        [
            ReviewedPair("correct", "paper", 1, 0, "correct_match"),
            ReviewedPair("missing", "paper", 2, 1, "should_be_missing"),
        ],
        input_provenance={"fixture": "unit"},
    )

    legacy_identity = report["labeled_metrics"]["legacy-2026"]["identity"]
    v2_identity = report["labeled_metrics"]["evidence-v2"]["identity"]
    assert legacy_identity["false_negative"] == 1
    assert v2_identity["true_positive"] == 1
    assert report["disagreement_count"] >= 1
    assert (
        report["labeled_metrics"]["evidence-v2"]["completeness"]["labeled_count"] == 0
    )
    assert (
        report["labeled_metrics"]["evidence-v2"]["truncation_direction"]["accuracy"]
        is None
    )
    assert report["labeled_metrics"]["evidence-v2"]["type_agreement"] == {
        "confirmed_identity_pair_count": 1,
        "available_type_count": 1,
        "accuracy": 0.0,
        "counts": {"mismatch": 1},
        "reason": (
            "gold_type_is_authoritative_after_pair_identity_was_human_confirmed"
        ),
    }
    assert report["operating_rates"]["evidence-v2"]["statement_count"] == 2
    assert report["disagreement_slices"]["newly_accepted"]["count"] == 1
    assert report["policy_configurations"]["legacy-2026"] == {
        "thresholds": {
            "min_composite": 78.0,
            "min_token_set": 72.0,
            "min_partial": 86.0,
            "min_len_ratio": 0.6,
            "cov_min_composite": 84.0,
            "cov_min_token_set": 88.0,
            "cov_min_recall": 0.82,
        },
        "lookahead": 120,
        "selection": "earliest_acceptable",
        "reorder_recovery": False,
        "accept_covered": False,
        "include_diagnostics": True,
    }
    assert (
        report["policy_configurations"]["evidence-v2"]["settings"][
            "accept_containment_between_full_anchors"
        ]
        is False
    )
    assert len(report["input_manifest"]["corpus_sha256"]) == 64
    assert len(report["input_manifest"]["reviewed_pairs_sha256"]) == 64
    assert report["evaluation_coverage"]["skipped_reviewed_row_count"] == 0
    [example] = report["disagreement_slices"]["newly_accepted"][
        "representative_examples"
    ]
    assert example["gold_excerpt"] == gold[0].content_raw
    assert example["reviewed_candidate_excerpt"] == gold[0].content_raw
