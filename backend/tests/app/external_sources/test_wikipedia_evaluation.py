from app.external_sources.wikipedia import WikipediaFetchResult, WikipediaSearchResult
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

    def fetch(
        self,
        article_id: str,
        *,
        cursor: str | None = None,
        max_chars: int,
    ):
        assert cursor is None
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
                "expected_text": "Euler's identity",
                "max_accepted_rank": 2,
                "limit": 2,
                "require_formula": True,
                "expected_formula": r"e^{i\pi}+1=0",
            }
        ],
    )

    assert results[0].observed_rank == 2
    assert results[0].substantive_text_present is True
    assert results[0].formula_readable is True
    assert results[0].fetch_window_count == 1
    assert results[0].windows_complete is True
    assert results[0].passed is True


class IncompleteFormulaAdapter(FakeAdapter):
    def fetch(
        self,
        article_id: str,
        *,
        cursor: str | None = None,
        max_chars: int,
    ):
        result = super().fetch(article_id, cursor=cursor, max_chars=max_chars)
        return WikipediaFetchResult(
            article_id=result.article_id,
            title=result.title,
            content="$e^{i\\pi}+1=0",
            next_cursor=None,
            sections=(),
            article_path=result.article_path,
            canonical_url=result.canonical_url,
        )


def test_judged_evaluator_rejects_incomplete_formula_windows() -> None:
    result = evaluate(
        IncompleteFormulaAdapter(),  # type: ignore[arg-type]
        [
            {
                "case_id": "formula",
                "query": "Euler identity",
                "expected_title": "Euler's identity",
                "max_accepted_rank": 2,
                "require_formula": True,
            }
        ],
    )[0]

    assert result.windows_complete is False
    assert result.passed is False


class PaginatedFormulaAdapter(FakeAdapter):
    def fetch(
        self,
        article_id: str,
        *,
        cursor: str | None = None,
        max_chars: int,
    ):
        content = "$e^{i\\pi}+1=0$ " if cursor is None else "continued text"
        return WikipediaFetchResult(
            article_id=article_id,
            title="Euler's identity",
            content=content,
            next_cursor="page-2" if cursor is None else None,
            sections=(),
            article_path="A/Euler's_identity",
            canonical_url="https://en.wikipedia.org/wiki/Euler's_identity",
        )


def test_judged_evaluator_checks_every_continuation_window() -> None:
    result = evaluate(
        PaginatedFormulaAdapter(),  # type: ignore[arg-type]
        [
            {
                "case_id": "formula",
                "query": "Euler identity",
                "expected_title": "Euler's identity",
                "max_accepted_rank": 2,
                "require_formula": True,
                "expected_formula": r"e^{i\pi}+1=0",
                "fetch_max_chars": 10,
            }
        ],
    )[0]

    assert result.fetch_window_count == 2
    assert result.windows_complete is True
    assert result.passed is True
