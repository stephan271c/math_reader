import unittest

from doc_processing.research_pipeline.s06_analysis.audit_numeric_reference_targets import (
    audit_response,
    extract_numeric_reference,
    repair_response,
)


class AuditNumericReferenceTargetsTests(unittest.TestCase):
    def test_extract_numeric_reference_matches_simple_case(self) -> None:
        self.assertEqual(extract_numeric_reference("Theorem 4.4"), ("theorem", "4.4"))
        self.assertEqual(extract_numeric_reference("example 3.5;"), ("example", "3.5"))
        self.assertIsNone(extract_numeric_reference("Theorems 4.4 and 4.5"))

    def test_audit_counts_resolvable_and_unresolvable_cases(self) -> None:
        response = [
            {
                "type": "Theorem",
                "author_label": "4.4",
                "system_number": "Theorem.4.4",
                "references": [],
            },
            {
                "type": "Example",
                "author_label": "5",
                "system_number": "5",
                "references": [
                    {"raw": "Theorem 4.4", "kind": "absolute", "target": "Theorem.4.4"},
                    {"raw": "Example 9.1", "kind": "absolute", "target": "9.1"},
                ],
            },
        ]

        report = audit_response(response)
        counts = report["counts"]

        self.assertEqual(counts["candidate_references"], 2)
        self.assertEqual(counts["statement_system_number_mismatch"], 1)
        self.assertEqual(counts["resolvable_references"], 1)
        self.assertEqual(counts["resolvable_target_mismatch"], 1)
        self.assertEqual(counts["unresolvable_references"], 1)
        self.assertEqual(counts["unresolvable_target_nonnull"], 1)

    def test_repair_can_canonicalize_and_rewrite_targets(self) -> None:
        response = [
            {
                "type": "Theorem",
                "author_label": "4.4",
                "system_number": "Theorem.4.4",
                "references": [],
            },
            {
                "type": "Example",
                "author_label": "5",
                "system_number": "5",
                "references": [
                    {"raw": "Theorem 4.4", "kind": "absolute", "target": "Theorem.4.4"},
                    {"raw": "Example 9.1", "kind": "absolute", "target": "9.1"},
                ],
            },
        ]

        repaired, repair_counts = repair_response(
            response,
            canonicalize_labeled_system_numbers=True,
            rewrite_resolvable_targets=True,
            null_unresolvable_targets=True,
        )

        self.assertEqual(repair_counts["system_number_rewrites"], 1)
        self.assertEqual(repair_counts["reference_target_rewrites"], 1)
        self.assertEqual(repair_counts["reference_target_nullings"], 1)
        self.assertEqual(repaired[0]["system_number"], "4.4")
        self.assertEqual(repaired[1]["references"][0]["target"], "4.4")
        self.assertIsNone(repaired[1]["references"][1]["target"])

    def test_repair_prefers_current_system_number_without_canonicalization(
        self,
    ) -> None:
        response = [
            {
                "type": "Example",
                "author_label": "3.5",
                "system_number": "12",
                "references": [],
            },
            {
                "type": "Theorem",
                "author_label": "8",
                "system_number": "8",
                "references": [
                    {"raw": "Example 3.5", "kind": "absolute", "target": None}
                ],
            },
        ]

        repaired, repair_counts = repair_response(
            response,
            canonicalize_labeled_system_numbers=False,
            rewrite_resolvable_targets=True,
            null_unresolvable_targets=False,
        )

        self.assertEqual(repair_counts["reference_target_rewrites"], 1)
        self.assertEqual(repaired[1]["references"][0]["target"], "12")


if __name__ == "__main__":
    unittest.main()
