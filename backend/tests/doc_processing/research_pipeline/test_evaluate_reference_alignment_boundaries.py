from doc_processing.research_pipeline.s06_analysis.evaluate_reference_alignment_boundaries import (
    _maximum_option_matches,
)


def test_maximum_option_matches_reassigns_ambiguous_target() -> None:
    gold = [("statement|0", "theorem"), ("statement|1", "theorem")]
    predicted = [
        (frozenset(("statement|0", "statement|1")), "theorem"),
        (frozenset(("statement|0",)), "theorem"),
    ]

    assert _maximum_option_matches(gold, predicted) == 2


def test_maximum_option_matches_preserves_reference_kind() -> None:
    gold = [("statement|0", "lemma")]
    predicted = [(frozenset(("statement|0",)), "theorem")]

    assert _maximum_option_matches(gold, predicted) == 0
