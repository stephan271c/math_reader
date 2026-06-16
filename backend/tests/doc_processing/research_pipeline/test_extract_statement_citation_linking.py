from pathlib import Path
import tempfile

import pytest

from doc_processing.research_pipeline.s02_tex_extract.latex_utils.references.bibliography import (
    extract_bibliography_registry,
)
from tests.doc_processing.research_pipeline.extract_statement_linking_helpers import (
    _link,
)


def test_citation_semantic_links_to_bibliography_ref_object() -> None:
    tex = "\\begin{remark}By \\\\cite{smith24}.\\end{remark}\n"
    statements, ref_objects = _link(tex)
    ref = statements[0]["references"][0]

    assert ref["kind"] == "semantic"
    assert "citation_items" not in ref
    assert "_citation_item" not in ref
    assert ref["target_collection"] == "ref_objects"
    assert ref["target_index"] == 0
    assert ref_objects[0]["object_type"] == "bibliography"
    assert ref_objects[0]["bib_key"] == "smith24"


@pytest.mark.parametrize(
    ("tex", "bibliography_registry", "expected_refs"),
    [
        pytest.param(
            "\\begin{remark}By Theorem 2.1 [smith24].\\end{remark}\n",
            None,
            [
                {
                    "bib_key": "smith24",
                    "citation_statement_number": "2.1",
                    "citation_locator": "2.1",
                    "citation_statement_type": "theorem",
                    "target_index": 0,
                }
            ],
            id="numeric-single-key",
        ),
        pytest.param(
            "\\begin{remark}By [Smith, Theorem 2.1].\\end{remark}\n",
            {
                "Smith": {
                    "bib_key": "Smith",
                    "citation_marker": "S",
                    "entry_text": "Smith.",
                    "source_file": "paper.tex",
                }
            },
            [
                {
                    "bib_key": "Smith",
                    "citation_statement_number": "2.1",
                    "citation_locator": "2.1",
                    "citation_statement_type": "theorem",
                    "target_index": 0,
                }
            ],
            id="alphabetic-single-key",
        ),
        pytest.param(
            "\\begin{remark}By [AB16, CD17, Theorem 2.1].\\end{remark}\n",
            {
                "AB16": {
                    "bib_key": "AB16",
                    "citation_marker": "1",
                    "entry_text": "AB.",
                    "source_file": "paper.tex",
                },
                "CD17": {
                    "bib_key": "CD17",
                    "citation_marker": "2",
                    "entry_text": "CD.",
                    "source_file": "paper.tex",
                },
            },
            [
                {
                    "bib_key": "AB16",
                    "citation_statement_number": "2.1",
                    "citation_locator": "2.1",
                    "citation_statement_type": "theorem",
                    "target_index": 0,
                },
                {
                    "bib_key": "CD17",
                    "citation_statement_number": "2.1",
                    "citation_locator": "2.1",
                    "citation_statement_type": "theorem",
                    "target_index": 1,
                },
            ],
            id="numeric-multi-key",
        ),
        pytest.param(
            "\\begin{remark}By [Smith, Jones, Theorem 2.1].\\end{remark}\n",
            {
                "Smith": {
                    "bib_key": "Smith",
                    "citation_marker": "S",
                    "entry_text": "Smith.",
                    "source_file": "paper.tex",
                },
                "Jones": {
                    "bib_key": "Jones",
                    "citation_marker": "J",
                    "entry_text": "Jones.",
                    "source_file": "paper.tex",
                },
            },
            [
                {
                    "bib_key": "Smith",
                    "citation_statement_number": "2.1",
                    "citation_locator": "2.1",
                    "citation_statement_type": "theorem",
                    "target_index": 0,
                },
                {
                    "bib_key": "Jones",
                    "citation_statement_number": "2.1",
                    "citation_locator": "2.1",
                    "citation_statement_type": "theorem",
                    "target_index": 1,
                },
            ],
            id="alphabetic-multi-key",
        ),
    ],
)
def test_citation_locator_links_bibliography_keys_without_duplicate_absolute_orphans(
    tex: str,
    bibliography_registry: dict[str, dict[str, str]] | None,
    expected_refs: list[dict[str, str | int]],
) -> None:
    statements, ref_objects = _link(
        tex,
        bibliography_registry=bibliography_registry,
        aux_bib_key_to_marker={} if bibliography_registry is not None else None,
    )
    refs = statements[0]["references"]
    expected_bib_keys = [str(expected_ref["bib_key"]) for expected_ref in expected_refs]

    assert len(refs) == len(expected_refs)
    assert [
        {
            "kind": ref["kind"],
            "citation_statement_number": ref["citation_statement_number"],
            "citation_locator": ref["citation_locator"],
            "citation_statement_type": ref["citation_statement_type"],
            "target_collection": ref["target_collection"],
            "target_index": ref["target_index"],
        }
        for ref in refs
    ] == [
        {
            "kind": "semantic",
            "citation_statement_number": expected_ref["citation_statement_number"],
            "citation_locator": expected_ref["citation_locator"],
            "citation_statement_type": expected_ref["citation_statement_type"],
            "target_collection": "ref_objects",
            "target_index": expected_ref["target_index"],
        }
        for expected_ref in expected_refs
    ]
    assert not any(ref["orphaned"] for ref in refs)
    assert all("citation_items" not in ref for ref in refs)
    assert all("_citation_item" not in ref for ref in refs)
    assert [ref_object["object_type"] for ref_object in ref_objects] == [
        "bibliography"
    ] * len(expected_bib_keys)
    assert [ref_object["bib_key"] for ref_object in ref_objects] == expected_bib_keys


def test_citation_semantic_case_insensitive_lookup_links() -> None:
    tex = "\\begin{remark}By \\\\cite{Smith24}.\\end{remark}\n"
    statements, ref_objects = _link(tex)
    ref = statements[0]["references"][0]

    assert ref["target_collection"] == "ref_objects"
    assert ref["target_index"] == 0
    assert ref_objects[0]["bib_key"] == "smith24"


def test_citation_semantic_links_using_biblatex_bbl_entry_registry() -> None:
    tex = "\\begin{remark}By \\\\cite{stacks-project}.\\end{remark}\n"
    with tempfile.TemporaryDirectory() as tmpdir:
        source_dir = Path(tmpdir)
        (source_dir / "main.bbl").write_text(
            r"\\entry{fixture-biblatex-entry}{misc}{}{}", encoding="utf-8"
        )
        registry = extract_bibliography_registry(
            source_dir,
            tex_contents={"main.tex": ""},
            aux_bib_key_to_marker={},
        )
    statements, ref_objects = _link(
        tex, bibliography_registry=registry, aux_bib_key_to_marker={}
    )
    ref = statements[0]["references"][0]

    assert ref["target_collection"] == "ref_objects"
    assert ref["target_index"] == 0
    assert ref_objects[0]["object_type"] == "bibliography"
    assert ref_objects[0]["bib_key"] == "fixture-biblatex-entry"
    assert ref_objects[0]["provenance"] == "source_registry"


def test_citation_semantic_links_to_aux_bibliography_object_when_registry_missing() -> (
    None
):
    tex = "\\begin{remark}By \\\\cite{stacks-project}.\\end{remark}\n"
    statements, ref_objects = _link(
        tex,
        bibliography_registry={},
        aux_bib_key_to_marker={"fixture-biblatex-entry": "77"},
    )
    ref = statements[0]["references"][0]

    assert ref["target_collection"] == "ref_objects"
    assert ref["target_index"] == 0
    assert ref_objects[0]["object_type"] == "bibliography"
    assert ref_objects[0]["bib_key"] == "fixture-biblatex-entry"
    assert ref_objects[0]["source_file"] == "_aux"
    assert ref_objects[0]["source_file_rel"] == "_aux"
    assert ref_objects[0]["provenance"] == "aux_bibcite"
