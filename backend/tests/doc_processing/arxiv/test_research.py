from __future__ import annotations

from datetime import date

import pytest

from doc_processing.arxiv.research import (
    ArxivAtomParseError,
    ArxivRenderer,
    ArxivResearchContractError,
    ArxivSearchQuery,
    admit_versioned_arxiv_id,
    convert_arxiv_html,
    parse_arxiv_atom,
    read_arxiv_window,
    renderer_url,
)


def _atom(*, duplicate: bool = False, identity: str = "2012.40076v2") -> bytes:
    entry = f"""
  <entry>
    <id>https://arxiv.org/abs/{identity}</id>
    <updated>2024-02-03T04:05:06Z</updated>
    <published>2024-01-02T03:04:05Z</published>
    <title>  Synthetic   zeta\n widget atlas </title>
    <summary>An invented fixture abstract with $x+y$.</summary>
    <author><name>Zara Fixture</name></author>
    <author><name>Niko Example</name></author>
    <category term="math.CT"/>
    <category term="math.AG"/>
  </entry>"""
    return f"""<?xml version="1.0"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  {entry}
  {entry if duplicate else ""}
</feed>""".encode()


def test_search_query_builds_bounded_escaped_official_parameters() -> None:
    query = ArxivSearchQuery(
        'adjunction "units"',
        authors=("Example, Niko",),
        categories=("math.CT",),
        submitted_from=date(2024, 1, 2),
        submitted_until=date(2024, 2, 3),
        limit=7,
    )

    assert query.api_params() == (
        (
            "search_query",
            'all:"adjunction \\"units\\"" AND au:"Example, Niko" '
            "AND cat:math.CT AND submittedDate:[202401020000 TO 202402032359]",
        ),
        ("start", "0"),
        ("max_results", "7"),
        ("sortBy", "relevance"),
        ("sortOrder", "descending"),
    )


@pytest.mark.parametrize(
    "value",
    [
        "2012.40076",
        "https://arxiv.org/abs/2012.40076v2",
        "arXiv:2012.40076v2",
        " 2012.40076v2",
        "2012.40076v0",
    ],
)
def test_read_identity_admits_only_canonical_bare_versioned_ids(value: str) -> None:
    with pytest.raises(ArxivResearchContractError):
        admit_versioned_arxiv_id(value)


def test_read_identity_supports_modern_and_legacy_exact_ids() -> None:
    assert admit_versioned_arxiv_id("2012.40076v2") == "2012.40076v2"
    assert admit_versioned_arxiv_id("math/0312999v2") == "math/0312999v2"
    assert renderer_url(ArxivRenderer.official, "2012.40076v2") == (
        "https://arxiv.org/html/2012.40076v2"
    )
    assert renderer_url(ArxivRenderer.ar5iv, "math/0312999v2") == (
        "https://ar5iv.labs.arxiv.org/html/math/0312999v2"
    )


def test_atom_parser_returns_exact_versioned_metadata_and_deduplicates() -> None:
    results = parse_arxiv_atom(_atom(duplicate=True), limit=5)

    assert len(results) == 1
    result = results[0]
    assert result.versioned_arxiv_id == "2012.40076v2"
    assert result.title == "Synthetic zeta widget atlas"
    assert result.authors == ("Zara Fixture", "Niko Example")
    assert result.abstract == "An invented fixture abstract with $x+y$."
    assert result.categories == ("math.CT", "math.AG")
    assert result.published.isoformat() == "2024-01-02T03:04:05+00:00"
    assert result.updated.isoformat() == "2024-02-03T04:05:06+00:00"
    assert result.canonical_abstract_url == ("https://arxiv.org/abs/2012.40076v2")
    assert result.html_availability == "unknown"


@pytest.mark.parametrize(
    "payload",
    [
        b"not xml",
        b"<html/>",
        _atom(identity="2012.40076"),
        _atom(identity="https://attacker.example/2012.40076v2"),
    ],
)
def test_atom_parser_rejects_malformed_or_unversioned_entries(payload: bytes) -> None:
    with pytest.raises((ArxivAtomParseError, ArxivResearchContractError)):
        parse_arxiv_atom(payload, limit=5)


def test_html_conversion_prefers_tex_annotation_and_retains_mathml_fallback() -> None:
    document = convert_arxiv_html(
        b"""<!doctype html><html><head><title>Exact Paper</title></head>
        <body><nav>not paper</nav><main>
        <h1>Introduction</h1>
        <p>Inline <math alttext="wrong">
          <semantics><mrow><mi>x</mi></mrow>
          <annotation encoding="application/x-tex">\\alpha + x</annotation>
          </semantics></math> survives.</p>
        <h2>Fallback</h2>
        <p><math display="block"><mrow><mi>y</mi><mo>=</mo><mn>2</mn></mrow></math></p>
        </main></body></html>""",
        versioned_arxiv_id="2012.40076v2",
        renderer=ArxivRenderer.official,
    )

    assert document.title == "Exact Paper"
    assert [(section.section_id, section.title) for section in document.sections] == [
        ("lead", "Overview"),
        ("section-1", "Introduction"),
        ("section-2", "Fallback"),
    ]
    markdown = "\n".join(section.markdown for section in document.sections)
    assert "$\\alpha + x$" in markdown
    assert "wrong" not in markdown
    assert '<math display="block"><mrow><mi>y</mi>' in markdown
    assert "not paper" not in markdown


def test_bounded_section_windows_are_exact_and_cursor_is_identity_bound() -> None:
    body = "Paragraph one.\n\n" + ("second sentence " * 20)
    document = convert_arxiv_html(
        f"<html><head><title>Cursor Paper</title></head><body>"
        f"<h1>Long section</h1><p>{body}</p></body></html>".encode(),
        versioned_arxiv_id="2012.40076v2",
        renderer=ArxivRenderer.official,
    )
    first = read_arxiv_window(document, section_id="section-1", max_chars=60)
    assert first.section_title == "Long section"
    assert 1 <= len(first.content) <= 60
    assert first.next_cursor is not None

    second = read_arxiv_window(document, cursor=first.next_cursor, max_chars=60)
    section = document.sections[1]
    assert section.markdown.startswith(first.content + second.content)

    other = convert_arxiv_html(
        b"<html><head><title>Other</title></head><body><p>text</p></body></html>",
        versioned_arxiv_id="2012.40077v1",
        renderer=ArxivRenderer.official,
    )
    with pytest.raises(ArxivResearchContractError, match="another paper"):
        read_arxiv_window(other, cursor=first.next_cursor)
