from __future__ import annotations

from datetime import date
import xml.etree.ElementTree as ET

import pytest

from doc_processing.arxiv.research import (
    ArxivAtomParseError,
    ArxivHtmlConversionError,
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


def test_html_conversion_keeps_title_as_metadata_and_defaults_to_body_lead() -> None:
    document = convert_arxiv_html(
        b"""<!doctype html><html><head><title>Exact &amp; Paper</title>
        <meta name="citation_title" content="not body">
        <script>head script is not paper</script></head>
        <body><nav>not paper</nav><main>
        <div class="ltx_abstract"><p>A substantive abstract before headings.</p></div>
        <h1>Introduction</h1>
        <p>The first substantive section.</p>
        <h2>Fallback</h2>
        <p>Another section.</p>
        </main></body></html>""",
        versioned_arxiv_id="2012.40076v2",
        renderer=ArxivRenderer.official,
    )

    assert document.title == "Exact & Paper"
    assert [(section.section_id, section.title) for section in document.sections] == [
        ("lead", "Overview"),
        ("section-1", "Introduction"),
        ("section-2", "Fallback"),
    ]
    default_window = read_arxiv_window(document)
    assert default_window.content == "A substantive abstract before headings."
    markdown = "\n".join(section.markdown for section in document.sections)
    assert "Exact & Paper" not in markdown
    assert "head script is not paper" not in markdown
    assert "not paper" not in markdown


def test_html_conversion_defaults_to_first_heading_without_a_body_lead() -> None:
    document = convert_arxiv_html(
        b"""<html><head><title>Heading Paper</title></head><body>
        <h1>Introduction</h1><p>Actual paper content.</p></body></html>""",
        versioned_arxiv_id="2012.40076v2",
        renderer=ArxivRenderer.official,
    )

    assert [(section.section_id, section.title) for section in document.sections] == [
        ("section-1", "Introduction")
    ]
    assert read_arxiv_window(document).content == (
        "# Introduction\n\nActual paper content."
    )


def test_html_conversion_rejects_title_without_substantive_body() -> None:
    with pytest.raises(ArxivHtmlConversionError):
        convert_arxiv_html(
            b"""<html><head><title>Only a title</title>
            <style>body { display: none }</style></head>
            <body><nav>navigation</nav><footer>footer</footer></body></html>""",
            versioned_arxiv_id="2012.40076v2",
            renderer=ArxivRenderer.official,
        )


@pytest.mark.parametrize(
    "encoding",
    [
        "application/tex",
        "APPLICATION/TEX",
        "application/x-tex",
        "application/x-latex",
        "text/x-tex",
    ],
)
def test_html_conversion_decodes_visible_and_tex_references_exactly_once(
    encoding: str,
) -> None:
    document = convert_arxiv_html(
        f"""<html><head><title>Entity Paper</title></head><body>
        <p>Visible: &lt; &gt; &amp; &quot; &apos; &#60; &#x3e;.</p>
        <p>Inline <math alttext="wrong"><semantics><mrow><mi>x</mi></mrow>
        <annotation encoding="{encoding}">a &lt; b &gt; c &amp; d &quot;q&quot; &apos;s&apos; &#60; &#x3e;</annotation></semantics></math>.</p>
        <p><math display="block"><semantics><mrow><mi>y</mi></mrow>
        <annotation encoding="{encoding}">y &gt; &#48;</annotation>
        </semantics></math></p></body></html>""".encode(),
        versioned_arxiv_id="2012.40076v2",
        renderer=ArxivRenderer.official,
    )

    markdown = document.sections[0].markdown
    assert "Visible: < > & \" ' < >." in markdown
    assert "$a < b > c & d \"q\" 's' < >$" in markdown
    assert "$$y > 0$$" in markdown
    assert "wrong" not in markdown
    assert "&lt;" not in markdown


def test_html_conversion_without_tex_retains_mathml_not_alttext() -> None:
    document = convert_arxiv_html(
        b"""<html><head><title>Fallback Paper</title></head><body><p>Formula
        <math alttext="$not_tex$" aria-label="also not TeX">
        <mrow><mi>x</mi><mo>+</mo><mn>1</mn></mrow></math>.</p></body></html>""",
        versioned_arxiv_id="2012.40076v2",
        renderer=ArxivRenderer.official,
    )

    markdown = document.sections[0].markdown
    assert markdown.startswith("Formula\n        <math")
    start = markdown.index("<math")
    end = markdown.index("</math>") + len("</math>")
    root = ET.fromstring(markdown[start:end])
    assert "".join(root.itertext()).replace("\n", "").replace(" ", "") == "x+1"
    assert root.attrib["alttext"] == "$not_tex$"
    assert root.attrib["aria-label"] == "also not TeX"


@pytest.mark.parametrize(
    ("display", "annotation", "expected"),
    [
        (None, r"\[x + 1\]", "$x + 1$"),
        (None, "$$x + 1$$", "$x + 1$"),
        ("block", "$x + 1$", "$$x + 1$$"),
        ("block", r"\(x + 1\)", "$$x + 1$$"),
    ],
)
def test_tex_delimiters_follow_math_display_context(
    display: str | None,
    annotation: str,
    expected: str,
) -> None:
    display_attribute = f' display="{display}"' if display is not None else ""
    document = convert_arxiv_html(
        (
            "<html><head><title>Delimiter Paper</title></head><body><p>"
            f'<math{display_attribute}><annotation encoding="application/x-tex">'
            f"{annotation}</annotation></math></p></body></html>"
        ).encode(),
        versioned_arxiv_id="2012.40076v2",
        renderer=ArxivRenderer.official,
    )

    assert document.sections[0].markdown == expected


def test_html_conversion_retains_valid_mathml_without_double_escaping() -> None:
    document = convert_arxiv_html(
        b"""<html><head><title>MathML Paper</title></head><body><p>
        <math display="block" data-note="a &lt; b &amp; c"><mrow><mi>a</mi>
        <mspace width="1&amp;2"/><mo>&lt;</mo><mi>b</mi><mo>&amp;</mo><mi>c</mi>
        <mo>&#62;</mo><mo>&#x3e;</mo></mrow></math>
        </p></body></html>""",
        versioned_arxiv_id="2012.40076v2",
        renderer=ArxivRenderer.official,
    )

    markdown = document.sections[0].markdown
    start = markdown.index("<math")
    end = markdown.index("</math>") + len("</math>")
    raw_mathml = markdown[start:end]
    root = ET.fromstring(raw_mathml)
    assert "".join(root.itertext()).replace("\n", "").replace(" ", "") == "a<b&c>>"
    assert root.attrib["data-note"] == "a < b & c"
    mspace = root.find(".//mspace")
    assert mspace is not None
    assert mspace.attrib == {"width": "1&2"}
    assert "&amp;lt;" not in raw_mathml
    assert "&amp;amp;" not in raw_mathml


@pytest.mark.parametrize(
    "body",
    [
        b"<p><strong></strong><em> </em><code></code><a href='/'> </a><br></p>",
        b"<h1> </h1>",
        b"<math><mrow><mspace width='1em'/></mrow></math>",
    ],
)
def test_html_conversion_rejects_formatting_without_visible_or_math_content(
    body: bytes,
) -> None:
    with pytest.raises(ArxivHtmlConversionError):
        convert_arxiv_html(
            b"<html><head><title>Formatting</title></head><body>"
            + body
            + b"</body></html>",
            versioned_arxiv_id="2012.40076v2",
            renderer=ArxivRenderer.official,
        )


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
    section = document.sections[0]
    assert section.markdown.startswith(first.content + second.content)

    other = convert_arxiv_html(
        b"<html><head><title>Other</title></head><body><p>text</p></body></html>",
        versioned_arxiv_id="2012.40077v1",
        renderer=ArxivRenderer.official,
    )
    with pytest.raises(ArxivResearchContractError, match="another paper"):
        read_arxiv_window(other, cursor=first.next_cursor)

    other_renderer = convert_arxiv_html(
        b"<html><head><title>Cursor Paper</title></head><body>text</body></html>",
        versioned_arxiv_id="2012.40076v2",
        renderer=ArxivRenderer.ar5iv,
    )
    with pytest.raises(ArxivResearchContractError, match="another renderer"):
        read_arxiv_window(other_renderer, cursor=first.next_cursor)


@pytest.mark.parametrize("cursor", ["not-base64", "e30", "a" * 513])
def test_read_rejects_malformed_cursors(cursor: str) -> None:
    document = convert_arxiv_html(
        b"<html><head><title>Paper</title></head><body>text</body></html>",
        versioned_arxiv_id="2012.40076v2",
        renderer=ArxivRenderer.official,
    )

    with pytest.raises(ArxivResearchContractError, match="invalid arXiv cursor"):
        read_arxiv_window(document, cursor=cursor)
