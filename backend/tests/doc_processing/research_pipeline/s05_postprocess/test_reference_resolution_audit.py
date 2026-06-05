import unittest

from doc_processing.research_pipeline.s05_postprocess.programmatic_reference_audit.audit_config import (
    ReferenceFuzzyConfig,
)
from doc_processing.research_pipeline.s05_postprocess.programmatic_reference_audit.locator_matching import (
    build_locator_candidate_edges,
    consume_exact_matches,
    locator_similarity,
    ordered_fuzzy_match,
    pair_same_locator_wrong_type,
)


def make_statement_entry(
    statement_type: str, locator: str, raw: str | None = None
) -> dict:
    raw_value = raw or f"{statement_type.title()} {locator}"
    return {
        "category": "statement",
        "statement_type": statement_type,
        "locator": locator,
        "signature": f"statement:{statement_type}|{locator}",
        "raw": raw_value,
    }


class ReferenceResolutionAuditTests(unittest.TestCase):
    def test_build_locator_candidate_edges_filters_same_signature_pairs(self) -> None:
        structured = [make_statement_entry("theorem", "2.1")]
        programmatic = [make_statement_entry("theorem", "2.1")]

        self.assertEqual(build_locator_candidate_edges(structured, programmatic), [])

    def test_build_locator_candidate_edges_filters_incompatible_partitions(
        self,
    ) -> None:
        structured = [make_statement_entry("theorem", "2.1")]
        programmatic = [make_statement_entry("lemma", "2.2")]

        self.assertEqual(build_locator_candidate_edges(structured, programmatic), [])

    def test_build_locator_candidate_edges_uses_default_predicate(self) -> None:
        structured = [make_statement_entry("theorem", "2.10")]
        programmatic = [make_statement_entry("theorem", "2.20")]

        self.assertEqual(build_locator_candidate_edges(structured, programmatic), [])

    def test_build_locator_candidate_edges_accepts_custom_predicate(self) -> None:
        structured = [make_statement_entry("theorem", "2.10")]
        programmatic = [make_statement_entry("theorem", "2.20")]

        edges = build_locator_candidate_edges(
            structured,
            programmatic,
            score_is_eligible=lambda score: score["composite"] >= 50.0,
        )

        self.assertEqual(len(edges), 1)
        self.assertEqual(edges[0]["score"]["composite"], 51.25)

    def test_build_locator_candidate_edges_returns_annotated_public_shape(
        self,
    ) -> None:
        structured = [make_statement_entry("theorem", "2.10.1")]
        programmatic = [make_statement_entry("theorem", "2.10.2")]

        edges = build_locator_candidate_edges(structured, programmatic)

        self.assertEqual(len(edges), 1)
        edge = edges[0]
        self.assertIn("high_confidence", edge)
        self.assertIsInstance(edge["structured_best_alternative_margin"], float)
        self.assertIsInstance(edge["programmatic_best_alternative_margin"], float)
        self.assertNotIn("eligible", edge)
        self.assertEqual(
            edge["structured_best_alternative_margin"],
            edge["score"]["composite"],
        )
        self.assertEqual(
            edge["programmatic_best_alternative_margin"],
            edge["score"]["composite"],
        )

    def test_consume_exact_matches_counts_identical_signatures(self) -> None:
        structured = [make_statement_entry("theorem", "2.1")]
        programmatic = [make_statement_entry("theorem", "2.1")]

        remaining_structured, remaining_programmatic, exact_matches = (
            consume_exact_matches(structured, programmatic)
        )

        self.assertEqual(exact_matches, 1)
        self.assertEqual(remaining_structured, [])
        self.assertEqual(remaining_programmatic, [])

    def test_pair_same_locator_wrong_type_detects_mismatch(self) -> None:
        structured = [make_statement_entry("theorem", "2.1")]
        programmatic = [make_statement_entry("lemma", "2.1")]

        remaining_structured, remaining_programmatic, mismatches = (
            pair_same_locator_wrong_type(
                structured,
                programmatic,
            )
        )

        self.assertEqual(remaining_structured, [])
        self.assertEqual(remaining_programmatic, [])
        self.assertEqual(mismatches[0]["issue_type"], "same_locator_wrong_type")

    def test_ordered_fuzzy_match_flags_same_type_wrong_locator(self) -> None:
        structured = [make_statement_entry("theorem", "2.10.1")]
        programmatic = [make_statement_entry("theorem", "2.10.2")]

        remaining_structured, remaining_programmatic, mismatches, ambiguities = (
            ordered_fuzzy_match(
                structured,
                programmatic,
            )
        )

        self.assertEqual(remaining_structured, [])
        self.assertEqual(remaining_programmatic, [])
        self.assertEqual(ambiguities, [])
        self.assertEqual(mismatches[0]["issue_type"], "same_type_wrong_locator")

    def test_ordered_fuzzy_match_accepts_configured_thresholds(self) -> None:
        structured = [make_statement_entry("theorem", "2.10.1")]
        programmatic = [make_statement_entry("theorem", "2.10.2")]

        strict_config = ReferenceFuzzyConfig(
            ambig_min_composite=98.0,
            ambig_min_edit=98.0,
            high_min_composite=99.0,
            high_min_edit=99.0,
            margin_min=8.0,
        )
        remaining_structured, remaining_programmatic, mismatches, ambiguities = (
            ordered_fuzzy_match(
                structured,
                programmatic,
                strict_config,
            )
        )

        self.assertEqual(mismatches, [])
        self.assertEqual(ambiguities, [])
        self.assertEqual(remaining_structured, structured)
        self.assertEqual(remaining_programmatic, programmatic)

    def test_ordered_fuzzy_match_reports_ambiguity_when_multiple_candidates_compete(
        self,
    ) -> None:
        structured = [make_statement_entry("theorem", "2.1")]
        programmatic = [make_statement_entry("theorem", "2.2")]

        remaining_structured, remaining_programmatic, mismatches, ambiguities = (
            ordered_fuzzy_match(
                structured,
                programmatic,
            )
        )

        self.assertEqual(remaining_structured, [])
        self.assertEqual(remaining_programmatic, [])
        self.assertEqual(mismatches, [])
        self.assertEqual(len(ambiguities), 1)
        self.assertEqual(ambiguities[0]["issue_type"], "ambiguous")

    def test_locator_similarity_rewards_single_segment_numeric_typos(self) -> None:
        score = locator_similarity("2.10", "2.11")

        self.assertTrue(score["single_segment_numeric_typo"])
        self.assertEqual(score["differing_segment_position"], 1)

    def test_locator_similarity_scoring_orders_common_reference_typos(self) -> None:
        exact = locator_similarity("3.20", "3.20")
        one_digit = locator_similarity("3.21", "3.20")
        top_level_change = locator_similarity("5.20", "4.20")
        different_segment_count = locator_similarity("4.3", "4.10")
        appendix = locator_similarity("A.3", "A.4")

        self.assertGreater(exact["composite"], one_digit["composite"])
        self.assertTrue(one_digit["single_segment_numeric_typo"])
        self.assertGreaterEqual(one_digit["effective_edit_ratio"], 82.0)
        self.assertLess(top_level_change["composite"], one_digit["composite"])
        self.assertTrue(different_segment_count["segment_count_match"])
        self.assertLess(
            different_segment_count["composite"], top_level_change["composite"]
        )
        self.assertTrue(appendix["single_segment_numeric_typo"])
