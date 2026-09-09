import unittest

from doc_processing.references.classification import assign_analysis_status


class ReferenceResolutionClassificationTests(unittest.TestCase):
    def test_assign_analysis_status_distinguishes_success_citation_failure(
        self,
    ) -> None:
        success_ref = {"resolved_index": 2}
        multi_success_ref = {"resolved_indices": [2, 3]}
        equation_success_ref = {"equation_link": {"status": "linked_bbox_only"}}
        citation_flag_ref = {"citation_reference": True}
        citation_ref = {"citation_items": ["ABC01"]}
        citation_statement_ref = {
            "citation_statement_type": "theorem",
            "citation_statement_number": "3.6",
        }
        equation_failure_ref = {"equation_link": {"status": "not_found"}}
        failure_ref = {"raw": "Lemma 2"}

        self.assertEqual(assign_analysis_status(success_ref), "success")
        self.assertEqual(assign_analysis_status(multi_success_ref), "success")
        self.assertEqual(assign_analysis_status(equation_success_ref), "success")
        self.assertEqual(assign_analysis_status(citation_flag_ref), "citation")
        self.assertEqual(assign_analysis_status(citation_ref), "citation")
        self.assertEqual(assign_analysis_status(citation_statement_ref), "citation")
        self.assertEqual(assign_analysis_status(equation_failure_ref), "failure")
        self.assertEqual(assign_analysis_status(failure_ref), "failure")

    def test_assign_analysis_status_rejects_bool_resolved_index(self) -> None:
        with self.assertRaises(ValueError):
            assign_analysis_status({"resolved_index": True})
