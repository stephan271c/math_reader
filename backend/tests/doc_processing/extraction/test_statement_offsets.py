import unittest
import random

from doc_processing.extraction.prepared_statement_search import (
    PreparedStatementSearchContext,
)
from doc_processing.extraction.statement_offsets import (
    _align_token_sequences_semi_global_python,
    align_token_sequences_semi_global,
    enumerate_exact_fragment_span_matches,
    enumerate_proof_recovery_candidates,
    enumerate_statement_recovery_candidates,
)


class StatementOffsetsTests(unittest.TestCase):
    @staticmethod
    def _prepared(markdown: str, text: str):
        context = PreparedStatementSearchContext()
        scope = context.prepare_scope(
            scope_id="test", raw_text=markdown, document_start=0
        )
        return context, scope, context.prepare_query(text)

    def test_typed_candidates_preserve_exact_profiles_and_bounds(self) -> None:
        cases = (
            ("Theorem alpha.", "Theorem alpha.", "light_exact", "direct"),
            (
                "Theorem\n alpha.",
                "Theorem alpha.",
                "light_exact",
                "compact_whitespace",
            ),
            (
                "Proposition. x ∈ A implies x² is bounded.",
                r"Proposition. x \in A implies x^2 is bounded.",
                "token_exact",
                "normalized_full",
            ),
        )
        for markdown, statement, tier, strategy in cases:
            with self.subTest(tier=tier, strategy=strategy):
                _context, scope, query = self._prepared(markdown, statement)
                result = enumerate_statement_recovery_candidates(
                    scope,
                    query,
                    start_at=0,
                    end_at=len(markdown),
                    tiers=frozenset({"light_exact", "token_exact"}),
                )
                candidate = next(
                    item for item in result.candidates if item.tier == tier
                )
                self.assertEqual(candidate.strategy, strategy)
                self.assertEqual(candidate.span[0], 0)
                self.assertLessEqual(candidate.span[1], len(markdown))

    def test_exact_fragments_are_symmetric_and_tight(self) -> None:
        statement = " ".join(f"token{index}" for index in range(20))
        fragment_ranges = {
            "prefix": range(0, 8),
            "suffix": range(12, 20),
            "internal": range(6, 14),
        }

        for shape, token_range in fragment_ranges.items():
            with self.subTest(shape=shape):
                markdown = " ".join(f"token{index}" for index in token_range)
                _context, scope, query = self._prepared(markdown, statement)

                [match] = enumerate_exact_fragment_span_matches(scope, query)

                self.assertEqual(match.span, (0, len(markdown)))
                self.assertEqual(match.fragment_shape, shape)
                self.assertEqual(match.supported_token_count, 8)
                self.assertEqual(match.candidate_precision, 1.0)

    def test_semi_global_alignment_preserves_stable_tie_breaking(self) -> None:
        cases = (
            (
                ("a", "b"),
                ("x", "a", "c", "b", "y"),
                (1, 4, ((0, 1), (1, 3))),
            ),
            (
                ("a", "b", "a"),
                ("a", "a"),
                (0, 2, ((0, 0), (2, 1))),
            ),
            (
                ("a", "a"),
                ("a", "a", "a"),
                (0, 2, ((0, 0), (1, 1))),
            ),
        )

        for query, candidate, expected in cases:
            with self.subTest(query=query, candidate=candidate):
                alignment = align_token_sequences_semi_global(query, candidate)

                self.assertIsNotNone(alignment)
                assert alignment is not None
                self.assertEqual(
                    (
                        alignment.token_start,
                        alignment.token_end,
                        alignment.supported_pairs,
                    ),
                    expected,
                )

    def test_numba_alignment_matches_reference_on_tie_heavy_inputs(self) -> None:
        random_source = random.Random(20260805)

        for _case_index in range(500):
            query = tuple(
                random_source.choice("abcd")
                for _index in range(random_source.randint(1, 16))
            )
            candidate = tuple(
                random_source.choice("abcd")
                for _index in range(random_source.randint(1, 28))
            )

            self.assertEqual(
                align_token_sequences_semi_global(query, candidate),
                _align_token_sequences_semi_global_python(query, candidate),
            )

    def test_long_proof_short_circuits_on_full_exact_match(self) -> None:
        proof_tokens = tuple(f"proof{index}" for index in range(160))
        markdown = " ".join(proof_tokens)
        context, scope, query = self._prepared(markdown, markdown)

        result = enumerate_proof_recovery_candidates(
            scope,
            query,
            search_context=context,
        )

        self.assertTrue(result.candidates)
        self.assertTrue(
            all(
                candidate.tier in {"light_exact", "token_exact"}
                for candidate in result.candidates
            )
        )
        self.assertEqual(context.counters.proof_full_exact_short_circuits, 1)
        self.assertEqual(context.counters.proof_boundary_exact_short_circuits, 0)

    def test_long_proof_uses_exact_boundary_short_circuit(self) -> None:
        proof_tokens = tuple(f"proof{index}" for index in range(160))
        markdown_tokens = (*proof_tokens[:80], "ocrnoise", *proof_tokens[80:])
        markdown = " ".join(markdown_tokens)
        context, scope, query = self._prepared(markdown, " ".join(proof_tokens))

        result = enumerate_proof_recovery_candidates(
            scope,
            query,
            search_context=context,
        )

        [candidate] = result.candidates
        self.assertEqual(candidate.strategy, "boundary_exact_8")
        self.assertEqual(candidate.tier, "boundary_exact")
        self.assertEqual(candidate.span, (0, len(markdown)))
        self.assertEqual(context.counters.proof_boundary_exact_short_circuits, 1)
        self.assertEqual(context.counters.proof_endpoint_fast_paths, 0)
        self.assertEqual(context.counters.proof_endpoint_full_fallbacks, 0)

    def test_long_proof_uses_converged_fuzzy_endpoints_after_boundary_misses(
        self,
    ) -> None:
        proof_tokens = tuple(f"proof{index}" for index in range(160))
        markdown_tokens = ("ocrstart", *proof_tokens[1:-1], "ocrend")
        markdown = " ".join(markdown_tokens)
        context, scope, query = self._prepared(markdown, " ".join(proof_tokens))

        result = enumerate_proof_recovery_candidates(
            scope,
            query,
            search_context=context,
        )

        [candidate] = result.candidates
        self.assertEqual(candidate.strategy, "proof_endpoints_16_24")
        self.assertEqual(candidate.span, (0, len(markdown)))
        self.assertEqual(context.counters.proof_boundary_exact_short_circuits, 0)
        self.assertEqual(context.counters.proof_endpoint_fast_paths, 1)
        self.assertEqual(context.counters.proof_endpoint_full_fallbacks, 0)

    def test_long_proof_falls_back_when_endpoint_lengths_disagree(self) -> None:
        proof_tokens = tuple(f"proof{index}" for index in range(128))
        fuzzy_proof = ("ocrstart", *proof_tokens[1:-1], "ocrend")
        markdown_tokens = (
            *proof_tokens[:16],
            *(f"noise{index}" for index in range(34)),
            *fuzzy_proof,
        )
        markdown = " ".join(markdown_tokens)
        context, scope, query = self._prepared(markdown, " ".join(proof_tokens))

        result = enumerate_proof_recovery_candidates(
            scope,
            query,
            search_context=context,
        )

        [candidate] = result.candidates
        expected_start = markdown.index("ocrstart")
        self.assertEqual(candidate.strategy, "semi_global")
        self.assertEqual(candidate.span, (expected_start, len(markdown)))
        self.assertEqual(context.counters.proof_endpoint_fast_paths, 0)
        self.assertEqual(context.counters.proof_endpoint_full_fallbacks, 1)

    def test_fuzzy_internal_fragment_trims_to_supported_raw_tokens(self) -> None:
        statement = " ".join(f"token{index}" for index in range(20))
        markdown = " ".join(
            [
                *(f"token{index}" for index in range(5, 10)),
                "ocrnoise",
                *(f"token{index}" for index in range(10, 16)),
            ]
        )
        scoped_markdown = f"unrelated {markdown} trailing"
        _context, scope, query = self._prepared(scoped_markdown, statement)

        result = enumerate_statement_recovery_candidates(
            scope,
            query,
            tiers=frozenset({"fuzzy_fragment"}),
        )
        [match] = result.candidates

        start = scoped_markdown.index("token5")
        end = scoped_markdown.index(" trailing")
        self.assertEqual(match.span, (start, end))
        self.assertEqual(match.fragment_shape, "internal")
        self.assertEqual(match.supported_token_count, 11)
        assert match.candidate_precision is not None
        self.assertGreaterEqual(match.candidate_precision, 0.85)

    def test_all_tier_candidates_include_complete_two_sided_and_semi_global(
        self,
    ) -> None:
        statement_tokens = tuple(f"token{index}" for index in range(20))
        markdown_tokens = (
            *statement_tokens[:8],
            "smallocrinsertion",
            *statement_tokens[8:],
        )
        markdown = " ".join(markdown_tokens)
        _context, scope, query = self._prepared(markdown, " ".join(statement_tokens))

        result = enumerate_statement_recovery_candidates(scope, query)

        tiers = {candidate.tier for candidate in result.candidates}
        self.assertIn("two_sided", tiers)
        self.assertIn("semi_global", tiers)
        semi_global = next(
            candidate
            for candidate in result.candidates
            if candidate.tier == "semi_global"
        )
        self.assertEqual(semi_global.span, (0, len(markdown)))
        self.assertEqual(semi_global.method, "aligned_two_sided")
        self.assertEqual(semi_global.token_evidence.edits.insertions, 1)
        self.assertFalse(semi_global.is_fragment)

    def test_all_tier_candidates_retain_exact_and_fuzzy_fragment_facts(
        self,
    ) -> None:
        statement = " ".join(f"token{index}" for index in range(20))
        markdown = " ".join(
            [
                "unrelated",
                *(f"token{index}" for index in range(5, 10)),
                "ocrnoise",
                *(f"token{index}" for index in range(10, 16)),
                "trailing",
            ]
        )
        _context, scope, query = self._prepared(markdown, statement)

        result = enumerate_statement_recovery_candidates(scope, query)

        exact = [
            candidate
            for candidate in result.candidates
            if candidate.tier == "exact_fragment"
        ]
        fuzzy = [
            candidate
            for candidate in result.candidates
            if candidate.tier == "fuzzy_fragment"
        ]
        self.assertTrue(exact)
        self.assertTrue(fuzzy)
        self.assertTrue(all(candidate.is_fragment for candidate in (*exact, *fuzzy)))
        self.assertTrue(
            all(candidate.candidate_precision is not None for candidate in fuzzy)
        )

    def test_approximate_candidate_retains_ordered_sibling_islands(self) -> None:
        statement_tokens = tuple(f"token{index}" for index in range(20))
        markdown_tokens = (
            *statement_tokens[:8],
            "noise0",
            "noise1",
            "noise2",
            "noise3",
            *statement_tokens[12:],
        )
        markdown = " ".join(markdown_tokens)
        _context, scope, query = self._prepared(markdown, " ".join(statement_tokens))

        result = enumerate_statement_recovery_candidates(scope, query)
        candidate = next(
            item for item in result.candidates if item.tier == "semi_global"
        )

        assert candidate.alignment_group is not None
        islands = candidate.alignment_group.supported_islands
        self.assertEqual([island.source_order for island in islands], [0, 1])
        self.assertEqual(islands[0].query_token_span, (0, 8))
        self.assertEqual(islands[1].query_token_span, (12, 20))
        self.assertLess(islands[0].span[1], islands[1].span[0])
        self.assertEqual(
            candidate.alignment_group_id,
            candidate.alignment_group.source_token_span,
        )

    def test_truncation_is_scoped_to_approximate_tiers(self) -> None:
        statement = "alpha beta gamma delta epsilon zeta eta theta iota"
        markdown = f"{statement} separator {statement} separator {statement}"
        _context, scope, query = self._prepared(markdown, statement)

        result = enumerate_statement_recovery_candidates(
            scope,
            query,
            max_approximate_candidates=1,
        )

        self.assertEqual(
            result.truncated_tiers,
            frozenset({"semi_global", "fuzzy_fragment"}),
        )
        exact = [
            candidate
            for candidate in result.candidates
            if candidate.tier in {"light_exact", "token_exact"}
        ]
        approximate = [
            candidate
            for candidate in result.candidates
            if candidate.tier in result.truncated_tiers
        ]
        self.assertTrue(exact)
        self.assertTrue(approximate)
        self.assertTrue(all(not candidate.tier_truncated for candidate in exact))
        self.assertTrue(all(candidate.tier_truncated for candidate in approximate))

    def test_selected_exact_tiers_do_not_run_or_inherit_approximate_work(
        self,
    ) -> None:
        statement = "alpha beta gamma delta epsilon zeta eta theta iota"
        markdown = f"{statement} separator {statement} separator {statement}"
        _context, scope, query = self._prepared(markdown, statement)

        result = enumerate_statement_recovery_candidates(
            scope,
            query,
            max_approximate_candidates=1,
            tiers=frozenset({"light_exact", "token_exact"}),
        )

        self.assertEqual(
            {candidate.tier for candidate in result.candidates},
            {"light_exact"},
        )
        self.assertFalse(result.candidate_truncated)


if __name__ == "__main__":
    unittest.main()
