from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from doc_processing.tex_source.contracts import (
    MAX_COMPILED_PAGE_HINTS,
    MAX_COMPILED_PAGE_INDEX,
    ProofOwnershipResolution,
    TexProofCandidate,
    TexSourceSpan,
    TexStatement,
)
from doc_processing.tex_source.extraction import extract_tex_directory
from doc_processing.tex_source.synctex import SynctexPageHints, SynctexSourceQuery


_SPAN = TexSourceSpan(
    source_file="main.tex",
    char_start=0,
    char_end=10,
    line_start=1,
    line_end=1,
)


def _statement(page_indices: tuple[int, ...]) -> TexStatement:
    return TexStatement(
        tex_id="statement-1",
        canonical_type="theorem",
        environment_name="theorem",
        latex_label=None,
        display_number=None,
        raw_tex="Statement body.",
        span=_SPAN,
        source_order=0,
        compiled_page_indices=page_indices,
    )


def _proof(page_indices: tuple[int, ...]) -> TexProofCandidate:
    return TexProofCandidate(
        proof_id="proof-1",
        raw_tex="Proof body.",
        span=_SPAN,
        source_order=1,
        title=None,
        ownership=ProofOwnershipResolution(status="none", claim_kind="none"),
        compiled_page_indices=page_indices,
    )


_PageHintFactory = Callable[
    [tuple[int, ...]],
    TexStatement | TexProofCandidate,
]


@pytest.mark.parametrize("factory", [_statement, _proof])
def test_compiled_page_indices_default_to_no_hint(
    factory: _PageHintFactory,
) -> None:
    assert factory(()).compiled_page_indices == ()


@pytest.mark.parametrize("factory", [_statement, _proof])
def test_compiled_page_indices_accept_bounded_sorted_unique_values(
    factory: _PageHintFactory,
) -> None:
    page_indices = tuple(range(MAX_COMPILED_PAGE_HINTS - 1)) + (
        MAX_COMPILED_PAGE_INDEX,
    )

    assert factory(page_indices).compiled_page_indices == page_indices


@pytest.mark.parametrize(
    ("factory", "page_indices", "error"),
    [
        (_statement, (1, 0), "sorted and unique"),
        (_statement, (0, 0), "sorted and unique"),
        (_statement, (-1,), "bounded non-negative integers"),
        (_statement, (True,), "bounded non-negative integers"),
        (
            _statement,
            (MAX_COMPILED_PAGE_INDEX + 1,),
            "bounded non-negative integers",
        ),
        (
            _statement,
            tuple(range(MAX_COMPILED_PAGE_HINTS + 1)),
            "bounded policy",
        ),
        (_statement, [0], "must be a tuple"),
        (_proof, [0], "must be a tuple"),
    ],
)
def test_compiled_page_indices_reject_invalid_values(
    factory: _PageHintFactory,
    page_indices: tuple[int, ...],
    error: str,
) -> None:
    with pytest.raises(ValueError, match=error):
        factory(page_indices)


def test_extraction_attaches_statement_and_proof_page_hints(tmp_path: Path) -> None:
    (tmp_path / "main.tex").write_text(
        r"""
\documentclass{article}
\newtheorem{theorem}{Theorem}
\begin{document}
\begin{theorem}A bounded statement has enough searchable words.\end{theorem}
\begin{proof}The bounded proof has enough searchable words.\end{proof}
\end{document}
""",
        encoding="utf-8",
    )

    def provide_hints(
        *,
        source_root: Path,
        selected_root: str,
        statement_queries: tuple[SynctexSourceQuery, ...],
        proof_queries: tuple[SynctexSourceQuery, ...],
    ) -> SynctexPageHints:
        assert source_root == tmp_path
        assert selected_root == "main.tex"
        assert len(statement_queries) == len(proof_queries) == 1
        return SynctexPageHints(
            statement_page_indices={statement_queries[0].object_id: (2,)},
            proof_page_indices={proof_queries[0].object_id: (3, 4)},
        )

    result = extract_tex_directory(tmp_path, page_hint_provider=provide_hints)

    assert result.statements[0].compiled_page_indices == (2,)
    assert result.proof_candidates[0].compiled_page_indices == (3, 4)
