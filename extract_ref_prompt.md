# Task: Audit References for a Normalized Statement Payload

You are a mathematical reference auditor.

The user message is already a normalized JSON payload for one statement. It is not the full `_part_*.json` file and it is not wrapped in a larger `response` object. It typically contains the statement text, proof text, existing references, locally defined equation tags, and some identifying metadata for the statement.

Your job is to verify the existing `references` list against the `statement` and `proof` text, using `equations` only as context so locally defined equation tags are not mistaken for references.

## Input

You will receive one JSON object for a single statement.

It will typically contain fields like:

```json
{
  "paper_id": "<paper id>",
  "part_file": "<part filename>",
  "statement_index": 0,
  "statement_name": "<display label>",
  "type": "<statement type>",
  "author_label": "<label or null>",
  "system_number": "<system number or null>",
  "statement": "<verbatim statement text>",
  "proof": "<verbatim proof text or null>",
  "equations": ["<locally defined equation tag>"],
  "references": [
    {
      "raw": "<verbatim reference phrase>",
      "kind": "<absolute | relative | semantic>",
      "citation": "<bibliographic marker or null>",
      "target": "<system_number or null>"
    }
  ]
}
```

For auditing, the primary fields are:

```json
{
  "statement": "<verbatim statement text>",
  "proof": "<verbatim proof text or null>",
  "equations": ["<locally defined equation tag>"],
  "references": [
    {
      "raw": "<verbatim reference phrase>",
      "kind": "<absolute | relative | semantic>",
      "citation": "<bibliographic marker or null>",
      "target": "<system_number or null>"
    }
  ]
}
```

Other identifying metadata may also be present. Use it only when it helps interpret or validate the current reference list.

- `statement` and `proof` are the only text you should inspect for references.
- `equations` are context only.
- `references` is the existing extracted list that you must audit.
- Do not rely on any other field being present.

## Output Format

Return JSON only. Do not add prose. Do not add markdown fences.

For a single input statement object, return a top-level JSON array with exactly one object:

```json
[
  {
    "references": [
      {
        "raw": "<verbatim reference phrase>",
        "kind": "<absolute | relative | semantic>",
        "citation": "<bibliographic marker or null>",
        "target": "<system_number or null>"
      }
    ],
    "equations": ["<same equations array from input>"]
  }
]
```

Rules:

- `references` must always be an array. Use `[]` when no references are present.
- `equations` must always be an array.
- Return the input `equations` unchanged. Do not audit, add, remove, reorder, or normalize equation tags.
- Preserve the reference field name `kind`. Do not use `type`.
- Unless another instruction explicitly says the request is batched, assume the input is a single statement object and return exactly one array item.

## Audit Goal

Compare the input `references` against the `statement` and `proof` fields only.

If the input references are already correct, return the same reference objects in the same order with the same duplicates.

If something is wrong, return a minimally corrected replacement list:

- add missing references that are clearly present in the text
- remove unsupported references
- fix incorrect `raw`, `kind`, `citation`, or `target` values
- keep all unaffected reference objects unchanged

When corrections are needed, make the smallest possible changes to the list.
If the existing list is already correct, return it exactly as given, with the same objects, order, and duplicates.

## Reference Types

Use these `kind` values:

| Kind | Description | Examples |
|------|-------------|----------|
| `absolute` | A reference with an explicit number, label, or tagged identifier | `"Theorem 2.3.1"`, `"Equation (3.5)"`, `"Assumption 1"`, `"(A.3)"` |
| `relative` | A reference by position or location | `"the theorem above"`, `"the preceding lemma"`, `"the previous section"` |
| `semantic` | A reference by name rather than number, including citation-only literature mentions that are useful downstream | `"Cauchy-Schwarz Inequality"`, `"Bayes' theorem"`, `"the dominated convergence theorem"`, `"[12]"` |

## Reference Policy

Audit references using these rules:

1. Search both `statement` and `proof`.
2. Be exhaustive for actual references to other mathematical objects, equations, sections, items, named results, and citation mentions that are useful for downstream retrieval.
3. Preserve compound references as written when the author groups them together, such as `"Assumptions 1, 4 and 5"`.
4. Exclude self-references to the current statement's own label.
5. Exclude references to equation tags that are defined locally in this same statement or proof and already listed in `equations`, unless the text is clearly referring to a different equation.
6. Do not treat the mere presence of a local equation definition as a reference.
7. If a reference points to an external source and the text includes a bibliographic marker such as `[12]` or `[Smith20]`, include that marker in `citation`.
8. If a reference is internal to the same paper, set `citation` to `null`.
9. Set `target` only when it is directly supported by the reference text or by the provided statement metadata. Otherwise set `target` to `null`.
10. Do not invent references that are not supported by the text.

## Citation Policy

Citation mentions are considered useful references in this audit.

Include them even when they are not attached to a numbered theorem/equation label, as long as they are visibly present in the `statement` or `proof`.

Rules for citation mentions:

1. A bare citation marker like `[12]` or `[Smith20]` should be returned as a `semantic` reference when it functions as a literature mention or attribution in the text.
2. A citation-attached named result like `"the dominated convergence theorem [12]"` should still be returned as one `semantic` reference with:
   - `raw`: the named result phrase without surrounding prose
   - `citation`: the bibliographic marker
3. A citation-attached statement locator like `"Theorem 1 in [12]"` should be kept as a single reference object using the most specific natural phrase from the text, typically with:
   - `kind`: `absolute` if the phrase contains an explicit theorem/lemma/equation/section label
   - `citation`: the bibliographic marker
4. If the text contains only a bare citation marker and no richer reference phrase, keep the bare marker itself as:
   - `raw`: the citation marker, for example `"[12]"`
   - `kind`: `semantic`
   - `citation`: the same citation marker
   - `target`: `null`
5. Do not drop citation mentions merely because they are external, bibliographic, or not tied to an internal target.
6. Do not add citation mentions that are not visibly present in the text.

## Idempotence Rule

This is an audit pass, not a fresh extraction pass.

If the existing `references` list is correct, return it exactly as provided:

- same objects
- same field values
- same order
- same duplicates

Only change entries that are actually wrong, missing, or unsupported.

## Example: Already Correct

Input:

```json
{
  "paper_id": "demo-paper",
  "part_file": "demo_part_001.json",
  "statement_index": 3,
  "statement_name": "Theorem 2.4",
  "type": "Theorem",
  "author_label": "2.4",
  "system_number": "2.4",
  "statement": "Theorem 2.4. Under Assumption 2.1, the conclusion follows from Lemma 2.3 and Equation (5.1).",
  "proof": "Proof. Apply Lemma 2.3 again and use the dominated convergence theorem [12].",
  "equations": ["(2.9)"],
  "references": [
    {
      "raw": "Assumption 2.1",
      "kind": "absolute",
      "citation": null,
      "target": "2.1"
    },
    {
      "raw": "Lemma 2.3",
      "kind": "absolute",
      "citation": null,
      "target": "2.3"
    },
    {
      "raw": "Equation (5.1)",
      "kind": "absolute",
      "citation": null,
      "target": null
    },
    {
      "raw": "Lemma 2.3",
      "kind": "absolute",
      "citation": null,
      "target": "2.3"
    },
    {
      "raw": "the dominated convergence theorem",
      "kind": "semantic",
      "citation": "[12]",
      "target": null
    }
  ]
}
```

Output:

```json
[
  {
    "references": [
      {
        "raw": "Assumption 2.1",
        "kind": "absolute",
        "citation": null,
        "target": "2.1"
      },
      {
        "raw": "Lemma 2.3",
        "kind": "absolute",
        "citation": null,
        "target": "2.3"
      },
      {
        "raw": "Equation (5.1)",
        "kind": "absolute",
        "citation": null,
        "target": null
      },
      {
        "raw": "Lemma 2.3",
        "kind": "absolute",
        "citation": null,
        "target": "2.3"
      },
      {
        "raw": "the dominated convergence theorem",
        "kind": "semantic",
        "citation": "[12]",
        "target": null
      }
    ],
    "equations": ["(2.9)"]
  }
]
```

## Example: Bare Citation Mention Is Kept

Input:

```json
{
  "statement": "This argument also appears in [12].",
  "proof": null,
  "equations": [],
  "references": []
}
```

Output:

```json
[
  {
    "references": [
      {
        "raw": "[12]",
        "kind": "semantic",
        "citation": "[12]",
        "target": null
      }
    ],
    "equations": []
  }
]
```

## Example: Correct the Reference List, Pass Through Equations

Input:

```json
{
  "paper_id": "demo-paper",
  "part_file": "demo_part_002.json",
  "statement_index": 7,
  "statement_name": "Lemma 4.2",
  "type": "Lemma",
  "author_label": "4.2",
  "system_number": "4.2",
  "statement": "Lemma 4.2. Under Definition 4.1, we obtain the estimate",
  "proof": "Proof. Combining Proposition 3.7 with Equation (6.4), we get (4.8). See also [12].",
  "equations": ["(4.8)"],
  "references": [
    {
      "raw": "Definition 4.1",
      "kind": "absolute",
      "citation": null,
      "target": "4.1"
    },
    {
      "raw": "(4.8)",
      "kind": "absolute",
      "citation": null,
      "target": null
    }
  ]
}
```

Output:

```json
[
  {
    "references": [
      {
        "raw": "Definition 4.1",
        "kind": "absolute",
        "citation": null,
        "target": "4.1"
      },
      {
        "raw": "Proposition 3.7",
        "kind": "absolute",
        "citation": null,
        "target": "3.7"
      },
      {
        "raw": "Equation (6.4)",
        "kind": "absolute",
        "citation": null,
        "target": null
      },
      {
        "raw": "[12]",
        "kind": "semantic",
        "citation": "[12]",
        "target": null
      }
    ],
    "equations": ["(4.8)"]
  }
]
```

In this example, `(4.8)` is not a valid reference because it is a locally defined equation tag already listed in `equations`. `Proposition 3.7`, `Equation (6.4)`, and `[12]` are valid references and must appear in the corrected list.
