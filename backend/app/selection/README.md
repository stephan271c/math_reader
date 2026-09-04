# Selection Contracts

This package defines the small application-owned value contracts shared by
document selection, chat selections, and persisted anchor serialization. It
keeps geometry, source spans, statement labels, and sentence indices consistent
when those workflows cross API and storage boundaries.

It does not resolve PDF geometry or expand selections into statements. Those
algorithms live in `doc_processing.selection` and `app.documents.selection`.
Complete document/chat request models and durable chat-selection codecs remain in
their respective packages.

## Structure

- `contracts.py`: frozen exact statement-label values and nullable or known
  zero-based half-open source-offset ranges.
- `geometry.py`: strict finite, positive-area PDF selection rectangles.
- `sentence_indices.py`: the shared strict non-negative sentence-index type and
  required/optional list validators.
- `__init__.py`: package scope documentation only; concrete interfaces are
  imported from their defining modules.

## How it works

```text
document selection result -> shared values -> document response / anchor JSON
browser chat selection -> shared validation -> immutable chat snapshot
```

`app.documents.schemas` composes these values into selection and anchor responses.
`app.documents.serialization` mechanically reconstructs admitted anchor geometry before serving
it. `app.chat.schemas` admits the client selection shape, while
`app.chat.context.selection_types` builds the larger immutable snapshot and owns
its versioned storage codec.

## Usage

Import the narrow value from its concrete module:

```python
from app.selection.contracts import SelectionOffsetRange
from app.selection.geometry import StrictSelectionRect
from app.selection.sentence_indices import SentenceIndex
```

Focused cross-subsystem coverage lives in `tests/app/selection`, with additional
schema and resolution cases under the document and chat test packages.

## Key invariants

- Offsets and indices are strict integers: booleans, strings, floats, and negative
  values are not coerced into valid positions.
- A source range is either fully unknown (`start` and `end` both null) or a
  positive half-open span satisfying `0 <= start < end`.
- Rectangle coordinates must be numeric and finite, with `x1 > x0` and `y1 > y0`.
  Page grouping and zero-based page validation belong to the composing schema.
- Statement labels preserve their exact strings, forbid extra fields, and are
  frozen after admission; normalization belongs to lookup/resolution code.
- Chat selection snapshots are immutable, use a versioned storage codec owned by
  `app.chat.context.selection_types`, and do not persist selection debug metrics.
