import unittest

from doc_processing.references.audit_config import ReferenceFuzzyConfig
from doc_processing.references.locator_matching import (
    _consume_exact_matches,
    _locator_similarity,
    _ordered_fuzzy_match,
    _pair_same_locator_wrong_type,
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
    def test_consume_exact_matches_counts_identical_signatures(self) -> None:
        structured = [make_statement_entry("theorem", "2.1")]
        programmatic = [make_statement_entry("theorem", "2.1")]

        remaining_structured, remaining_programmatic, exact_matches = (
            _consume_exact_matches(structured, programmatic)
        )

        self.assertEqual(exact_matches, 1)
        self.assertEqual(remaining_structured, [])
        self.assertEqual(remaining_programmatic, [])

    def test_pair_same_locator_wrong_type_detects_mismatch(self) -> None:
        structured = [make_statement_entry("theorem", "2.1")]
        programmatic = [make_statement_entry("lemma", "2.1")]

        remaining_structured, remaining_programmatic, mismatches = (
            _pair_same_locator_wrong_type(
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
            _ordered_fuzzy_match(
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
            _ordered_fuzzy_match(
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
            _ordered_fuzzy_match(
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
        score = _locator_similarity("2.10", "2.11")

        self.assertTrue(score["single_segment_numeric_typo"])
        self.assertEqual(score["differing_segment_position"], 1)
