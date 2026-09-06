from app.external_sources.html_markdown import html_to_markdown


def test_conversion_preserves_tex_and_ordinary_structure() -> None:
    document = html_to_markdown(
        """
        <article>
          <p>Lead with
            <math><semantics><mi>x</mi><annotation encoding="application/x-tex">x &amp; y</annotation></semantics></math>.
          </p>
          <h2>Definition</h2>
          <p>A <strong>widget</strong> has:</p>
          <ul><li>closure</li><li>an identity</li></ul>
          <math display="block"><semantics><mrow/><annotation encoding="application/tex">a^2+b^2=c^2</annotation></semantics></math>
          <script>discard me</script>
        </article>
        """
    )

    assert "$x & y$" in document.markdown
    assert "$$\na^2+b^2=c^2\n$$" in document.markdown
    assert "A **widget** has:" in document.markdown
    assert "- closure" in document.markdown
    assert "discard me" not in document.markdown
    assert [section.title for section in document.sections] == [
        "Introduction",
        "Definition",
    ]


def test_conversion_retains_mathml_when_exact_tex_is_unavailable() -> None:
    mathml = '<math aria-label="x"><mrow><mi>x</mi></mrow></math>'

    document = html_to_markdown(f"<p>Formula {mathml} remains.</p>")

    assert mathml in document.markdown


def test_heading_hierarchy_keeps_parent_section_context() -> None:
    document = html_to_markdown(
        "<h2>Parent</h2><p>parent text</p>"
        "<h3>Child</h3><p>child text</p>"
        "<h2>Next</h2><p>next text</p>"
    )

    assert [section.title for section in document.sections] == [
        "Parent",
        "Child",
        "Next",
    ]
    assert "child text" in document.sections[0].markdown
    assert "next text" not in document.sections[0].markdown


def test_conversion_ignores_complete_head_and_starts_with_body_content() -> None:
    document = html_to_markdown(
        "<html><head><title>Synthetic title</title>"
        "<meta name='description' content='metadata'>"
        "<style>discard style</style></head><body>"
        "<h1>Real heading</h1><p>Substantive article text.</p></body></html>"
    )

    assert "Synthetic title" not in document.markdown
    assert "discard style" not in document.markdown
    assert document.markdown.startswith("# Real heading")
    assert "Substantive article text." in document.sections[0].markdown


def test_inline_formatting_preserves_word_boundaries() -> None:
    assert (
        html_to_markdown(
            "<p>A <b>widget</b> is <i>composable</i> and <code>bounded</code> here.</p>"
        ).markdown
        == "A **widget** is *composable* and `bounded` here."
    )
