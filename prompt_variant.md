# Task: Extract Mathematical Statements

You are a mathematical document parser. Your task is to extract all formal mathematical statements from the provided text and return them as a JSON array.

## Statement Types

Identify statements matching these categories:
- **Foundational**: Definition, Notation, Assumption
- **Computational**: Algorithm, Example, Exercise, Problem  
- **Commentary**: Remark, Observation
- **Results**: Lemma, Proposition, Theorem, Corollary, Conjecture, Claim

## Output Format

Return a JSON array where each object has the following structure:

```json
{
  "type": "<category>",
  "author_label": "<label or null>",
  "system_number": "<numbering>",
  "inferred": <boolean>,
  "statement": "<verbatim text>",
  "proof": "<verbatim text or null>"
}
```

### Field Definitions

| Field | Description |
|-------|-------------|
| `type` | One of: `Definition`, `Notation`, `Algorithm`, `Example`, `Remark`, `Assumption`, `Observation`, `Lemma`, `Proposition`, `Theorem`, `Corollary`, `Conjecture`, `Claim`, `Problem`, `Exercise` |
| `author_label` | The explicit numbering from the source text (e.g., `"2.3.1"` from "Theorem 2.3.1"). Set to `null` if no label exists. |
| `system_number` | A hierarchical identifier for ordering. Equals `author_label` when present. For unlabeled statements, append `.1`, `.2`, etc. to the last labeled statement's number. |
| `inferred` | `false` if the author explicitly marked the statement with a type keyword (e.g., "Theorem", "Definition"). `true` if you classified it based on content/context. |
| `statement` | The complete mathematical statement, copied verbatim including all LaTeX. |
| `proof` | The complete proof text if present, copied verbatim. Set to `null` if no proof is provided. |

## Numbering Examples

Given this sequence:
1. **Theorem 2.3.1** (labeled) → `author_label: "2.3.1"`, `system_number: "2.3.1"`
2. **Unlabeled example** → `author_label: null`, `system_number: "2.3.1.1"`
3. **Unlabeled remark** → `author_label: null`, `system_number: "2.3.1.2"`
4. **Corollary 2.3.2** (labeled) → `author_label: "2.3.2"`, `system_number: "2.3.2"`

## Guidelines

1. **Preserve formatting**: Copy statements and proofs exactly as written, including all LaTeX markup.
2. **Include all proofs**: If a proof immediately follows a statement, capture it in the `proof` field.
3. **Be exhaustive**: Extract every identifiable mathematical statement, even if unlabeled.
4. **Maintain order**: Return statements in the order they appear in the source text.

## Incompleteness Handling

If a statement appears incomplete (for example, it ends with continuation cues like `then`, `where`, `with`, or starts an incomplete list/itemization), include the immediate follow-up equations or list lines needed to complete the statement. Stop when you reach a clear boundary such as:
- a `Proof` block,
- the next theorem-like statement heading,
- or the next section heading.
