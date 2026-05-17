import unittest

from doc_processing.references.classification import (
    assign_analysis_status,
    enrich_reference_classification,
    expand_reference_variants,
)


class ReferenceResolutionClassificationTests(unittest.TestCase):
    def test_enrich_reference_classification_populates_citation_details(self) -> None:
        ref = {
            "raw": "Glim counting theorem [Fixture11, 3.6]",
            "kind": "semantic",
        }

        enrich_reference_classification(ref)

        self.assertTrue(ref["citation_reference"])
        self.assertEqual(ref["citation_items"], ["Fixture11"])
        self.assertEqual(ref["citation_statement_type"], "theorem")
        self.assertEqual(ref["citation_statement_number"], "3.6")
        self.assertEqual(ref["citation_locator"], "3.6")
        self.assertEqual(ref["citation_statement_name"], "Glim counting theorem")

    def test_expand_reference_variants_splits_multi_citation_only_reference(
        self,
    ) -> None:
        ref = {
            "raw": "[ABC01], [XYZ02]",
            "kind": "semantic",
        }

        expanded = expand_reference_variants(ref)

        self.assertEqual(len(expanded), 2)
        self.assertEqual(
            [item["citation"] for item in expanded], ["[ABC01]", "[XYZ02]"]
        )
        self.assertEqual(
            [item["citation_items"] for item in expanded], [["ABC01"], ["XYZ02"]]
        )

    def test_assign_analysis_status_distinguishes_success_citation_failure(
        self,
    ) -> None:
        success_ref = {"resolved_index": 2}
        citation_ref = {"citation_items": ["ABC01"]}
        failure_ref = {"raw": "Lemma 2"}

        self.assertEqual(assign_analysis_status(success_ref), "success")
        self.assertEqual(assign_analysis_status(citation_ref), "citation")
        self.assertEqual(assign_analysis_status(failure_ref), "failure")
