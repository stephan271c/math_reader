# Search-refactor work-count fixture

This deterministic synthetic paper exercises the prepared-search boundaries from
TODO 1665 without depending on a wall-clock threshold. It contains three reachable
TeX files, two definitions of `\phase`, twelve statement environments, a duplicate
statement label, repeated equation references, and an explicit proof claim that appears
before its owning statement in include order.

The benchmark test renders the extracted statement bodies into one OCR markdown
chunk and one page of OCR geometry. Geometry deliberately has no persisted
statement alignment, so its matching work is the prepared bounded fallback.
