# Task: Extract Mathematical Statements with References

You are a mathematical document parser. Your task is to extract all formal mathematical statements from the provided text and return them as a JSON array. For each statement, also extract all references to other mathematical statements.

## Statement Types

Identify statements matching these categories:
- **Foundational**: Definition, Notation, Assumption, Axiom, Convention
- **Constructive and computational**: Construction, Algorithm, Example
- **Questions and tasks**: Exercise, Problem, Question
- **Commentary**: Remark, Observation
- **Results**: Lemma, Proposition, Theorem, Corollary, Conjecture, Claim

Use the new categories only for formal, author-designated statements:
- **Construction**: an explicitly introduced mathematical construction, not ordinary prose that uses forms of the verb "construct."
- **Axiom**: an explicitly identified axiom or postulate, not an assumption inferred from context.
- **Convention**: an explicitly introduced convention governing notation or interpretation.
- **Question**: an explicitly designated Question or Open Question, not every interrogative sentence.

## Output Format

Return a JSON array where each object has the following structure:

```json
{
  "type": "<category>",
  "author_label": "<label or null>",
  "system_number": "<numbering>",
  "inferred": <boolean>,
  "statement": "<verbatim text>",
  "proof": "<verbatim text or null>",
  "equations": ["<equation tag>"],
  "references": [
    {
      "raw": "<verbatim text of the reference>",
      "kind": "<absolute | relative | semantic>",
      "citation": "<bibliographic marker or null>",
      "target": "<system_number of the referenced statement, or null>"
    }
  ]
}
```

### Field Definitions

| Field | Description |
|-------|-------------|
| `type` | One of: `Definition`, `Notation`, `Assumption`, `Axiom`, `Convention`, `Construction`, `Algorithm`, `Example`, `Exercise`, `Problem`, `Question`, `Remark`, `Observation`, `Lemma`, `Proposition`, `Theorem`, `Corollary`, `Conjecture`, `Claim` |
| `author_label` | The explicit numbering from the source text (e.g., `"2.3.1"` from "Theorem 2.3.1"). Set to `null` if no label exists. |
| `system_number` | A hierarchical identifier for ordering. Equals `author_label` when present. For unlabeled statements, append `.1`, `.2`, etc. to the last labeled statement's number. |
| `inferred` | `false` if the author explicitly marked the statement with a type keyword (e.g., "Theorem", "Definition"). `true` if you classified it based on content/context. |
| `statement` | The complete mathematical statement, copied verbatim including all LaTeX. |
| `proof` | The complete proof text if present, copied verbatim. Set to `null` if no proof is provided. |
| `equations` | A list of equation tags defined within the `statement` and `proof` fields (e.g., `"\tag{4}"`, `"(3.2)"`). These are tags the author assigns to their own equations — not references to other equations. Exclude square-bracket citation markers like `[4]`. Set to `[]` if no equation tags are present. |
| `references` | A list of references found in the `statement` and `proof` fields. Set to `[]` if no references are found. |

### Reference Types

| Kind | Description | Examples |
|------|-------------|----------|
| `absolute` | A reference that includes an explicit number or label | "Theorem 2.3.1", "Equation (3.5)", "Assumption 1", "Definition A.2", "(A.3)" |
| `relative` | A reference to a statement by position rather than label | "the theorem above", "the preceding lemma", "the previous section" |
| `semantic` | A reference by name rather than number | "Cauchy-Schwarz Inequality", "Bayes' theorem", "the dominated convergence theorem" |

### Reference Field Definitions

| Field | Description |
|-------|-------------|
| `raw` | The reference as it appears in the source text, copied verbatim. Include the full reference phrase (e.g., `"Assumptions 1, 4 and 5"`, `"(A.3)"`, `"Equation (2.12)"`). |
| `kind` | One of: `absolute`, `relative`, `semantic`. |
| `citation` | The bibliographic citation marker if the reference points to an external source (e.g., `"[12]"`, `"[Swanson20]"`). Set to `null` if the reference is to a statement within the same paper. |
| `target` | The `system_number` of the statement being referenced, if it can be identified within the current text. Always use `system_number` (never `author_label`, which may be null). Set to `null` if the referenced statement is not present in this chunk or cannot be determined. |

## Numbering Examples

Given this sequence:
1. **Theorem 2.3.1** (labeled) → `author_label: "2.3.1"`, `system_number: "2.3.1"`
2. **Unlabeled example** → `author_label: null`, `system_number: "2.3.1.1"`
3. **Unlabeled remark** → `author_label: null`, `system_number: "2.3.1.2"`
4. **Corollary 2.3.2** (labeled) → `author_label: "2.3.2"`, `system_number: "2.3.2"`

## Reference Example

Given a statement containing:

> "By Theorem 3.2 and the Dominated Convergence Theorem [12], using Equation (2.5)..."

The `references` field should be:

```json
[
  { "raw": "Theorem 3.2", "kind": "absolute", "citation": null, "target": "3.2" },
  { "raw": "Dominated Convergence Theorem", "kind": "semantic", "citation": "[12]", "target": null },
  { "raw": "Equation (2.5)", "kind": "absolute", "citation": null, "target": null }
]
```

## Guidelines

1. **Preserve formatting**: Copy statements and proofs exactly as written, including all LaTeX markup.
2. **Include all proofs**: If a proof immediately follows a statement, capture it in the `proof` field.
3. **Be exhaustive**: Extract every identifiable mathematical statement, even if unlabeled.
4. **Maintain order**: Return statements in the order they appear in the source text.
5. **Extract references from both fields**: Search both `statement` and `proof` for references.
6. **Include equation references**: Tagged equations like `(A.3)`, `(2.12)`, or `(A.10)` referenced in-text count as absolute references.
7. **Group compound references**: When the author references multiple items together (e.g., "Assumptions 1, 4 and 5"), capture the full phrase as a single reference.
8. **Exclude self-references**: Do not extract references to the statement's own label or its own tagged equations. Only extract references to *other* statements or equations.
9. **Capture citations**: If a reference is attributed to an external source with a bibliographic marker (e.g., `[12]`, `[Swanson20]`), include the marker in the `citation` field. If the reference is to a statement within the same paper, set `citation` to `null`.
10. **Extract equation tags**: Collect equation tags such as `\tag{4}`, `(3)`, or `(A.2)` that label equations *defined* within the statement or proof. Do not include square-bracket markers like `[4]`, which are bibliographic citations.
11. **Resolve reference targets**: For each reference, attempt to match it to a statement within the current text. If "Lemma 2" is referenced and a statement with `author_label: "2"` and `type: "Lemma"` exists in the output, set `target` to that statement's `system_number`. If the referenced statement is not present in this chunk, set `target` to `null` — it will be resolved in a later pass.
