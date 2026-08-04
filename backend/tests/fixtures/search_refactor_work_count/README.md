# Search-refactor production parity fixture

This compact synthetic document is consumed by the real statement pipeline. It
has two extraction parts, three TeX files in include order, active early/late
macro definitions, duplicate labels, repeated theorem and equation references,
an accepted proof before its statement, an intervening statement that blocks a
different proof, two conservatively unlocated rows, persisted alignment for one
statement, and OCR-window fallback geometry for another.

`golden.json` is a reviewed semantic projection. It deliberately excludes
timings, temporary paths, generated identifiers, and incidental dictionary
representation. There is no automatic golden-update command.
