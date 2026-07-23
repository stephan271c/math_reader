from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any, cast

import pytest

from doc_processing.extraction.contracts import (
    ExtractedStatementPayload,
    NormalizedExtractionPayload,
)
from doc_processing.extraction.parts import (
    FlattenedStatement,
    admit_flattened_statements,
    attach_part_metadata,
    flatten_statement_payloads_strict,
)
import doc_processing.extraction.parts as parts_module


def _statement(**overrides: Any) -> ExtractedStatementPayload:
    payload: dict[str, Any] = {
        "type": "Theorem",
        "author_label": "1",
        "system_number": "1",
        "inferred": False,
        "statement": "Theorem 1. Every compact group is bounded.",
        "proof": None,
        "equations": ["1.1"],
        "references": [
            {
                "raw": "Lemma 1",
                "kind": "absolute",
                "citation": None,
                "target": "1",
            }
        ],
    }
    payload.update(overrides)
    return cast(ExtractedStatementPayload, payload)


def _normalized_payload(
    *,
    source_file: str,
    response: list[ExtractedStatementPayload],
) -> NormalizedExtractionPayload:
    return {
        "source_file": source_file,
        "model": "fixture-model",
        "usage": {},
        "finish_reason": None,
        "reasoning": [],
        "raw_response_chars": 0,
        "response": response,
    }


def test_strict_flattening_assigns_indices_and_part_metadata() -> None:
    statement_a = _statement(
        statement="Theorem 1. A.",
        type="Theorem",
        author_label="1",
        system_number="1",
    )
    statement_b = _statement(
        statement="Lemma 2. B.",
        type="Lemma",
        author_label="2",
        system_number="2",
    )
    statement_c = _statement(
        statement="Definition 3. C.",
        type="Definition",
        author_label="3",
        system_number="3",
    )

    flattened = flatten_statement_payloads_strict(
        [
            (
                "part_001.json",
                _normalized_payload(
                    source_file="chapter1.md",
                    response=[statement_a, statement_b],
                ),
            ),
            (
                "part_002.json",
                _normalized_payload(
                    source_file="chapter2.md",
                    response=[statement_c],
                ),
            ),
        ]
    )

    assert flattened.processed == 2
    assert flattened.skipped == 0
    assert flattened.source_files == ["chapter1.md", "chapter2.md"]
    assert flattened.valid_part_names == ["part_001.json", "part_002.json"]
    assert flattened.statements[0].equations == ("1.1",)
    assert flattened.statements[0].references == (("Lemma 1", "absolute", None, "1"),)
    assert [statement.to_payload() for statement in flattened.statements] == [
        {
            **statement_a,
            "index": 0,
            "part_file": "part_001.json",
            "part_statement_index": 0,
        },
        {
            **statement_b,
            "index": 1,
            "part_file": "part_001.json",
            "part_statement_index": 1,
        },
        {
            **statement_c,
            "index": 2,
            "part_file": "part_002.json",
            "part_statement_index": 0,
        },
    ]


def test_attach_part_metadata_preserves_extracted_statement_payload() -> None:
    statement = _statement()

    flattened = attach_part_metadata(
        statement,
        global_index=4,
        part_file="part_003.json",
        part_statement_index=2,
    )

    assert {
        key: value
        for key, value in flattened.to_payload().items()
        if key not in {"index", "part_file", "part_statement_index"}
    } == statement
    assert flattened.index == 4
    assert flattened.part_file == "part_003.json"
    assert flattened.part_statement_index == 2


def _flattened_payload(**overrides: Any) -> dict[str, Any]:
    payload = {
        **_statement(),
        "index": 0,
        "part_file": "part_001.json",
        "part_statement_index": 0,
    }
    payload.update(overrides)
    return payload


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("type", "theorem", "invalid type"),
        ("type", 1, "invalid type"),
        ("statement", 1, "not a string"),
        ("inferred", "false", "not boolean"),
        ("inferred", 0, "not boolean"),
        ("inferred", 1, "not boolean"),
        ("author_label", 1, "string.null"),
        ("proof", False, "string.null"),
        ("equations", "1.1", "string list"),
        ("equations", [1], "string list"),
        ("references", {}, "not a list"),
        ("references", ["Lemma 1"], "not an object"),
        ("index", True, "non-negative integer"),
        ("index", -1, "non-negative integer"),
        ("part_file", "", "non-empty string"),
        ("part_file", 1, "non-empty string"),
        ("part_statement_index", True, "non-negative integer"),
        ("part_statement_index", -1, "non-negative integer"),
    ],
)
def test_flattened_statement_admission_rejects_malformed_fields(
    field: str, value: object, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        FlattenedStatement.from_payload(_flattened_payload(**{field: value}))


@pytest.mark.parametrize("missing", ["type", "index", "part_file"])
def test_flattened_statement_admission_rejects_missing_fields(missing: str) -> None:
    payload = _flattened_payload()
    payload.pop(missing)

    with pytest.raises(ValueError, match="keys mismatch"):
        FlattenedStatement.from_payload(payload)


def test_flattened_statement_admission_rejects_unknown_fields() -> None:
    with pytest.raises(ValueError, match="keys mismatch"):
        FlattenedStatement.from_payload(_flattened_payload(unknown=True))


@pytest.mark.parametrize("kind", [[], {}, 1, True, None])
def test_flattened_statement_rejects_non_string_reference_kinds(kind: object) -> None:
    reference = {
        "raw": "Lemma 1",
        "kind": kind,
        "citation": None,
        "target": "1",
    }

    with pytest.raises(ValueError, match="invalid kind"):
        FlattenedStatement(_flattened_payload(references=[reference]))


@pytest.mark.parametrize("indices", [(0, 0), (0, 2), (1, 2)])
def test_flattened_statement_collection_requires_contiguous_indices(
    indices: tuple[int, int],
) -> None:
    payloads = [
        _flattened_payload(index=index, part_statement_index=position)
        for position, index in enumerate(indices)
    ]

    with pytest.raises(ValueError, match="contiguous and zero-based"):
        admit_flattened_statements(payloads)


def test_flattened_statement_owns_inputs_and_returns_fresh_payloads() -> None:
    payload = _flattened_payload()
    equations = payload["equations"]
    references = payload["references"]
    assert isinstance(equations, list)
    assert isinstance(references, list)
    reference = references[0]
    assert isinstance(reference, dict)
    admitted = FlattenedStatement(payload)

    equations.append("late")
    reference["raw"] = "Changed"

    first_payload = admitted.to_payload()
    first_payload["equations"].append("response-only")
    first_payload["references"][0]["raw"] = "Response-only"

    assert admitted.equations == ("1.1",)
    assert admitted.references == (("Lemma 1", "absolute", None, "1"),)
    assert admitted.to_payload() == _flattened_payload()
    with pytest.raises(AttributeError):
        admitted.part_file = "replacement.json"  # type: ignore[misc]


@pytest.mark.parametrize("field", ["equations", "references"])
def test_flattened_statement_rejects_list_subclasses(field: str) -> None:
    class UnsupportedList(list[object]):
        pass

    with pytest.raises(ValueError, match=field):
        FlattenedStatement(_flattened_payload(**{field: UnsupportedList()}))


def test_flattened_statement_rejects_dict_subclasses() -> None:
    class UnsupportedDict(dict[str, Any]):
        pass

    with pytest.raises(ValueError, match="payload must be an object"):
        FlattenedStatement(UnsupportedDict(_flattened_payload()))

    reference = UnsupportedDict(_statement()["references"][0])
    with pytest.raises(ValueError, match="reference 0 is not an object"):
        FlattenedStatement(_flattened_payload(references=[reference]))


def test_flattened_statement_has_one_non_mapping_construction_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0
    real_admit = parts_module.as_extracted_statement_payload

    def counted_admit(*args: Any, **kwargs: Any) -> ExtractedStatementPayload:
        nonlocal calls
        calls += 1
        return real_admit(*args, **kwargs)

    monkeypatch.setattr(parts_module, "as_extracted_statement_payload", counted_admit)
    admitted = FlattenedStatement.from_payload(_flattened_payload())

    assert calls == 1
    assert not isinstance(admitted, Mapping)
    with pytest.raises(TypeError):
        admitted["statement"]  # type: ignore[index]
    with pytest.raises(TypeError):
        replace(admitted, equations=("bypass",))

    with pytest.raises(TypeError, match="cannot be subclassed"):

        class InvalidFlattenedStatement(FlattenedStatement):
            pass


def test_fieldwise_or_malformed_direct_construction_cannot_bypass_admission() -> None:
    with pytest.raises(TypeError):
        FlattenedStatement(  # type: ignore[call-arg]
            type="Theorem",
            author_label=None,
            system_number=None,
            inferred=False,
            statement="Statement",
            proof=None,
            equations=("1",),
            references=(),
            index=0,
            part_file="part.json",
            part_statement_index=0,
        )
    with pytest.raises(ValueError, match="string list"):
        FlattenedStatement(_flattened_payload(equations="12"))
    with pytest.raises(ValueError, match="not an object"):
        FlattenedStatement(
            _flattened_payload(references=[("raw", "absolute", None, None)])
        )
