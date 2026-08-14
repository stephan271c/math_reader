from app.references.wikipedia import WikipediaFetchResult, WikipediaSearchResult
from scripts.evaluate_wikipedia_zim import evaluate


class FakeAdapter:
    def search(self, query: str, *, limit: int = 5):
        return tuple(
            WikipediaSearchResult(
                article_id=f"wikipedia:{index}",
                title=title,
                chunk=title,
                article_path=f"A/{title}",
                canonical_url=f"https://en.wikipedia.org/wiki/{title}",
            )
            for index, title in enumerate(("Distractor", "Euler's identity"))
        )[:limit]

    def fetch(self, article_id: str, *, max_chars: int):
        return WikipediaFetchResult(
            article_id=article_id,
            title="Euler's identity",
            content="$e^{i\\pi}+1=0$",
            next_cursor=None,
            sections=(),
            article_path="A/Euler's_identity",
            canonical_url="https://en.wikipedia.org/wiki/Euler's_identity",
        )


def test_judged_evaluator_records_rank_and_formula_fidelity() -> None:
    results = evaluate(
        FakeAdapter(),  # type: ignore[arg-type]
        [
            {
                "case_id": "formula",
                "query": "Euler identity",
                "expected_title": "Euler's identity",
                "max_accepted_rank": 2,
                "limit": 2,
                "require_formula": True,
            }
        ],
    )

    assert results[0].observed_rank == 2
    assert results[0].formula_readable is True
    assert results[0].passed is True
