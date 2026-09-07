# Search-refactor production parity fixture

This compact synthetic document is consumed by the real statement pipeline. It
has two extraction parts, three TeX files in include order, active early/late
macro definitions, duplicate labels, repeated theorem and equation references,
an accepted proof before its statement, an intervening statement that blocks a
different proof, one ambiguous unlocated row, one local best-effort approximation,
persisted alignment for one
statement, and OCR-window fallback geometry for another.

`golden.json` is a reviewed semantic projection. It deliberately excludes
timings, temporary paths, generated identifiers, and incidental dictionary
representation. There is no automatic golden-update command.

The reviewed statement-span counts are five exact matches, one mismatch, and one
unlocated row (`invalid_offsets`). Row 4 asks for "The cross-part theorem has its
exact authoritative remote wording." Its originating extraction part contains
only "The cross-part theorem has a nearby local approximation only." The retained
source span `[471, 531)` is a useful best-effort location, but its `weak_interval`
evidence is a mismatch against the extracted statement. Previously, adapting the
selected atom to reconciliation rebuilt it as an exact canonical match against
its own source substring, incorrectly reporting six exact matches. The revised
golden corrects only `exact: 6 -> 5` and `mismatch: 0 -> 1`; statement offsets,
geometry, proof ownership, references, and RAG boundaries remain identical.

The standalone exact LLM row 6 keeps its admitted canonical location through
reconciliation. Preserving that typed authority prevents final geometry from
appearing to promote a noncanonical location. The parity test checks both the
canonical carrier and the absence of authority-change warnings on both runs.
