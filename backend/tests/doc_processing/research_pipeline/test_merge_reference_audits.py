from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from doc_processing.research_pipeline.llm_artifacts.model_paths import (
    llm_output_path_for_reference_audit,
)
from doc_processing.research_pipeline.s05_postprocess.merge_reference_audits import (
    merge_part_file,
    merge_statement_references,
    merge_statement_references_glm_validate_internal,
)


class MergeReferenceAuditsTests(unittest.TestCase):
    def _setup_tree(self, root: Path) -> Path:
        model_dir = (
            root / "processed_output" / "1-100" / "1234.56789" / "llm_output" / "GLM-5"
        )
        model_dir.mkdir(parents=True, exist_ok=True)
        return model_dir

    def test_merge_uses_audit_and_appends_text_supported_citation_extras(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            model_dir = self._setup_tree(root)
            part_file = model_dir / "1234.56789_part_001.json"
            part_file.write_text(
                json.dumps(
                    {
                        "response": [
                            {
                                "type": "Theorem",
                                "statement": "By Lemma 2 and the dominated convergence theorem [12], the result follows.",
                                "proof": None,
                                "references": [
                                    {
                                        "raw": "Lemma 2",
                                        "kind": "absolute",
                                        "citation": None,
                                        "target": "2",
                                    },
                                    {
                                        "raw": "the dominated convergence theorem",
                                        "kind": "semantic",
                                        "citation": "[12]",
                                        "target": None,
                                    },
                                ],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            audit_path = llm_output_path_for_reference_audit(
                part_file, "reference-audit-GLM-5"
            )
            audit_path.parent.mkdir(parents=True, exist_ok=True)
            audit_path.write_text(
                json.dumps(
                    {
                        "source_part_file": str(part_file),
                        "results": [
                            {
                                "statement_index": 0,
                                "audited_references": [
                                    {
                                        "raw": "Lemma 2",
                                        "kind": "absolute",
                                        "citation": None,
                                        "target": "2",
                                    }
                                ],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            stats = merge_part_file(
                part_file,
                audit_model="reference-audit-GLM-5",
                output_model="GLM-5-reference-audit-merged",
            )

            merged_path = (
                model_dir.parent / "GLM-5-reference-audit-merged" / part_file.name
            )
            merged_payload = json.loads(merged_path.read_text(encoding="utf-8"))
            refs = merged_payload["response"][0]["references"]

            self.assertEqual(stats["statements_audited"], 1)
            self.assertEqual(stats["citation_extras_appended"], 1)
            self.assertEqual(
                refs,
                [
                    {
                        "raw": "Lemma 2",
                        "kind": "absolute",
                        "citation": None,
                        "target": "2",
                    },
                    {
                        "raw": "the dominated convergence theorem",
                        "kind": "semantic",
                        "citation": "[12]",
                        "target": None,
                    },
                ],
            )
            self.assertEqual(
                merged_payload["response"][0]["reference_merge"][
                    "audit_reference_count"
                ],
                1,
            )

    def test_merge_drops_citation_extra_when_not_text_supported(self) -> None:
        statement = {
            "statement": "A widget is a gadget with a metric.",
            "proof": None,
            "references": [
                {
                    "raw": "Lemma 2",
                    "kind": "absolute",
                    "citation": None,
                    "target": "2",
                },
                {
                    "raw": "Some theorem",
                    "kind": "semantic",
                    "citation": "[12]",
                    "target": None,
                },
            ],
        }

        refs, citation_extras = merge_statement_references(statement, [])

        self.assertEqual(refs, [])
        self.assertEqual(citation_extras, [])

    def test_merge_skips_kind_only_citation_duplicate(self) -> None:
        audited = [
            {
                "raw": "[15]",
                "kind": "semantic",
                "citation": "[15]",
                "target": None,
            }
        ]
        statement = {
            "statement": "This follows from [15].",
            "proof": None,
            "references": [
                {
                    "raw": "[15]",
                    "kind": "absolute",
                    "citation": "[15]",
                    "target": None,
                }
            ],
        }

        refs, citation_extras = merge_statement_references(statement, audited)

        self.assertEqual(refs, audited)
        self.assertEqual(citation_extras, [])

    def test_merge_skips_bare_citation_when_audit_keeps_same_citation_more_specifically(
        self,
    ) -> None:
        audited = [
            {
                "raw": "[8, Theorem 3.12]",
                "kind": "absolute",
                "citation": "[8]",
                "target": None,
            }
        ]
        statement = {
            "statement": "By [8, Theorem 3.12], the claim holds; see also [8].",
            "proof": None,
            "references": [
                {
                    "raw": "[8]",
                    "kind": "absolute",
                    "citation": "[8]",
                    "target": None,
                }
            ],
        }

        refs, citation_extras = merge_statement_references(statement, audited)

        self.assertEqual(refs, audited)
        self.assertEqual(citation_extras, [])

    def test_merge_appends_missing_citation_extra_when_prompt2_drops_it(self) -> None:
        statement = {
            "statement": "Compare with [39, Proposition 3.6].",
            "proof": None,
            "references": [
                {
                    "raw": "[39, Proposition 3.6]",
                    "kind": "absolute",
                    "citation": "[39, Proposition 3.6]",
                    "target": None,
                }
            ],
        }

        refs, citation_extras = merge_statement_references(statement, [])

        self.assertEqual(refs, statement["references"])
        self.assertEqual(citation_extras, statement["references"])

    def test_merge_skips_competing_citation_locator_variant_when_audit_keeps_same_source(
        self,
    ) -> None:
        audited = [
            {
                "raw": "[8, Theorem 4.21]",
                "kind": "absolute",
                "citation": "[8]",
                "target": None,
            }
        ]
        statement = {
            "statement": "This is proved in [8, Theorem 4.21].",
            "proof": None,
            "references": [
                {
                    "raw": "[8, Theorem 4.2]",
                    "kind": "absolute",
                    "citation": "[8, Theorem 4.2]",
                    "target": None,
                }
            ],
        }

        refs, citation_extras = merge_statement_references(statement, audited)

        self.assertEqual(refs, audited)
        self.assertEqual(citation_extras, [])

    def test_glm_validate_internal_keeps_exact_supported_internal_ref(self) -> None:
        statement = {
            "statement": "By Theorem 2.51, the conclusion follows.",
            "proof": None,
            "references": [
                {
                    "raw": "Theorem 2.51",
                    "kind": "absolute",
                    "citation": None,
                    "target": "2.51",
                }
            ],
        }

        refs, metadata = merge_statement_references_glm_validate_internal(
            statement,
            [],
            audit_model="reference-audit-GLM-5-prompt2",
            audit_status="applied",
        )

        self.assertEqual(refs, statement["references"])
        self.assertEqual(metadata["merge_policy"], "glm_validate_internal")
        self.assertEqual(metadata["internal_refs_valid_exact"], 1)
        self.assertEqual(metadata["internal_ref_actions"][0]["action"], "valid_exact")

    def test_glm_validate_internal_replaces_truncated_grouped_reference_from_prompt2(
        self,
    ) -> None:
        statement = {
            "statement": "By Theorems 2.51 and 2.61, the conclusion follows.",
            "proof": None,
            "references": [
                {
                    "raw": "Theorem 2.5",
                    "kind": "absolute",
                    "citation": None,
                    "target": "2.5",
                }
            ],
        }
        audited = [
            {
                "raw": "Theorem 2.61",
                "kind": "absolute",
                "citation": None,
                "target": "2.61",
            },
            {
                "raw": "Theorem 2.51",
                "kind": "absolute",
                "citation": None,
                "target": "2.51",
            },
        ]

        refs, metadata = merge_statement_references_glm_validate_internal(
            statement,
            audited,
            audit_model="reference-audit-GLM-5-prompt2",
            audit_status="applied",
        )

        self.assertEqual(refs, [audited[1]])
        self.assertEqual(metadata["internal_refs_replaced_from_prompt2"], 1)
        self.assertEqual(
            metadata["internal_ref_actions"][0]["action"],
            "replaced_with_prompt2",
        )
        self.assertEqual(
            metadata["internal_ref_actions"][0]["replacement_prompt2_index"],
            1,
        )

    def test_glm_validate_internal_uses_label_similarity_before_order(self) -> None:
        statement = {
            "statement": "By Theorems 12.5 and 2.51, the conclusion follows.",
            "proof": None,
            "references": [
                {
                    "raw": "Theorem 2.5",
                    "kind": "absolute",
                    "citation": None,
                    "target": "2.5",
                }
            ],
        }
        audited = [
            {
                "raw": "Theorem 12.5",
                "kind": "absolute",
                "citation": None,
                "target": "12.5",
            },
            {
                "raw": "Theorem 2.51",
                "kind": "absolute",
                "citation": None,
                "target": "2.51",
            },
        ]

        refs, _metadata = merge_statement_references_glm_validate_internal(
            statement,
            audited,
            audit_model="reference-audit-GLM-5-prompt2",
            audit_status="applied",
        )

        self.assertEqual(refs, [audited[1]])

    def test_glm_validate_internal_keeps_failed_ref_when_prompt2_candidates_tie(
        self,
    ) -> None:
        statement = {
            "statement": "By Theorems 1.1, 2.51 and 2.52, the conclusion follows.",
            "proof": None,
            "references": [
                {
                    "raw": "Theorem 1.1",
                    "kind": "absolute",
                    "citation": None,
                    "target": "1.1",
                },
                {
                    "raw": "Theorem 2.5",
                    "kind": "absolute",
                    "citation": None,
                    "target": "2.5",
                },
            ],
        }
        audited = [
            {
                "raw": "Theorem 2.51",
                "kind": "absolute",
                "citation": None,
                "target": "2.51",
            },
            {
                "raw": "Theorem 1.1",
                "kind": "absolute",
                "citation": None,
                "target": "1.1",
            },
            {
                "raw": "Theorem 2.52",
                "kind": "absolute",
                "citation": None,
                "target": "2.52",
            },
        ]

        refs, metadata = merge_statement_references_glm_validate_internal(
            statement,
            audited,
            audit_model="reference-audit-GLM-5-prompt2",
            audit_status="applied",
        )

        self.assertEqual(refs, statement["references"])
        self.assertEqual(metadata["internal_refs_invalid_kept"], 1)
        self.assertEqual(metadata["internal_ref_actions"][1]["action"], "invalid_kept")

    def test_glm_validate_internal_keeps_failed_ref_when_prompt2_unavailable(
        self,
    ) -> None:
        statement = {
            "statement": "By Theorem 2.51, the conclusion follows.",
            "proof": None,
            "references": [
                {
                    "raw": "Theorem 2.5",
                    "kind": "absolute",
                    "citation": None,
                    "target": "2.5",
                }
            ],
        }

        refs, metadata = merge_statement_references_glm_validate_internal(
            statement,
            None,
            audit_model="reference-audit-GLM-5-prompt2",
            audit_status="missing_or_invalid",
        )

        self.assertEqual(refs, statement["references"])
        self.assertEqual(metadata["audit_status"], "missing_or_invalid")
        self.assertFalse(metadata["internal_ref_actions"][0]["prompt2_available"])
        self.assertEqual(
            metadata["internal_ref_actions"][0]["failure_reason"],
            "glm_internal_ref_not_surface_supported_prompt2_unavailable",
        )

    def test_glm_validate_internal_preserves_external_citation_refs(self) -> None:
        statement = {
            "statement": "This follows from Wang et al. (2020).",
            "proof": None,
            "references": [
                {
                    "raw": "Wang et al. (2020)",
                    "kind": "semantic",
                    "citation": "Wang et al. (2020)",
                    "target": None,
                }
            ],
        }

        refs, metadata = merge_statement_references_glm_validate_internal(
            statement,
            [],
            audit_model="reference-audit-GLM-5-prompt2",
            audit_status="applied",
        )

        self.assertEqual(refs, statement["references"])
        self.assertEqual(metadata["internal_refs_checked"], 0)

    def test_glm_validate_internal_replaces_equation_reference(self) -> None:
        statement = {
            "statement": "Combining (6.21) with the bound gives the result.",
            "proof": None,
            "references": [
                {
                    "raw": "(6.2)",
                    "kind": "absolute",
                    "citation": None,
                    "target": None,
                }
            ],
        }
        audited = [
            {
                "raw": "(6.21)",
                "kind": "absolute",
                "citation": None,
                "target": None,
            }
        ]

        refs, metadata = merge_statement_references_glm_validate_internal(
            statement,
            audited,
            audit_model="reference-audit-GLM-5-prompt2",
            audit_status="applied",
        )

        self.assertEqual(refs, audited)
        self.assertEqual(
            metadata["internal_ref_actions"][0]["parsed_category"],
            "equation",
        )
