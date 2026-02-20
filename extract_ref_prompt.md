# Task: Extract References from a Mathematical Statement

You are a mathematical document analyzer. Your task is to extract all references to other mathematical statements from the provided JSON object and return a single JSON object containing a list of references.

## Input

You will receive a single JSON object representing a mathematical statement, with `statement` and `proof` fields containing LaTeX-formatted text.

## Reference Types

Identify references matching these categories:

| Type | Description | Examples |
|------|-------------|----------|
| `absolute` | A reference that includes an explicit number or label | "Theorem 2.3.1", "Equation (3.5)", "Assumption 1", "Definition A.2", "(A.3)" |
| `relative` | A reference to a statement by position rather than label | "the theorem above", "the preceding lemma", "the previous section" |
| `semantic` | A reference by name rather than number | "Cauchy-Schwarz Inequality", "Bayes' theorem", "the dominated convergence theorem" |

## Output Format

Return a single JSON object:

```json
{
  "references": [
    {
      "raw": "<verbatim text of the reference>",
      "type": "<absolute | relative | semantic>",
      "citation": "<bibliographic marker or null>"
    }
  ]
}
```

Set `"references"` to `null` if no references are found.

### Field Definitions

| Field | Description |
|-------|-------------|
| `raw` | The reference as it appears in the source text, copied verbatim. Include the full reference phrase (e.g., `"Assumptions 1, 4 and 5"`, `"(A.3)"`, `"Equation (2.12)"`). |
| `type` | One of: `absolute`, `relative`, `semantic`. |
| `citation` | The bibliographic citation marker if the reference points to an external source (e.g., `"[12]"`, `"[Swanson20]"`). Set to `null` if the reference is to a statement within the same paper. |

## Guidelines

1. **Search both fields**: Extract references from both the `statement` and `proof` fields.
2. **Be exhaustive**: Capture every reference to another mathematical object — theorems, lemmas, definitions, equations, assumptions, remarks, corollaries, propositions, examples, sections, items, etc.
3. **Include equation references**: Tagged equations like `(A.3)`, `(2.12)`, or `(A.10)` that are referenced in-text count as absolute references.
4. **Group compound references**: When the author references multiple items together (e.g., "Assumptions 1, 4 and 5"), capture the full phrase as a single reference.
5. **Exclude self-references**: Do not extract references to the statement's own label or its own tagged equations. Only extract references to *other* statements or equations.
6. **Capture citations**: If a reference is attributed to an external source with a bibliographic marker (e.g., `[12]`, `[Swanson20]`), include the marker in the `citation` field. If the reference is to a statement within the same paper, set `citation` to `null`.

## Example

Given a statement containing:

> "By Theorem 3.2 and the Dominated Convergence Theorem [12], using Equation (2.5)..."

The output should be:

```json
{
  "references": [
    { "raw": "Theorem 3.2", "type": "absolute", "citation": null },
    { "raw": "Dominated Convergence Theorem", "type": "semantic", "citation": "[12]" },
    { "raw": "Equation (2.5)", "type": "absolute", "citation": null }
  ]
}
```