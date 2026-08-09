# Historical AUX posture fixtures

This compact, synthetic source tree preserves the bibliography engine-fallback
shape exercised by the compiler-session integration test. The document contains
invented prose, authors, citations, and identifiers. Stable behavior is asserted
directly; this directory intentionally contains no extraction-result golden.

The `bibliography-fallback/source` tree is a fully synthetic LuaLaTeX fallback case. Its
`fontspec` dependency makes the first pdfLaTeX attempt fail while LuaLaTeX can
succeed. The source contains one invented conjecture, one figure label, and two
invented bibliography entries. The deterministic compact runner writes an
empty-number `\newlabel{fig:synthetic-grid}` between otherwise usable evidence,
proving that an absent display value does not discard the `ATLAS` and `BEACON`
`\bibcite` mappings.

`bibliography-fallback/synthetic-lualatex-fallback-source.tar.gz` packages only
that compact synthetic source tree for the deterministic fallback integration
test. A synthetic compiler runner asserts failed pdfLaTeX followed by successful
LuaLaTeX, then compares direct extraction with the application archive adapter
and the retained legacy payload. The final oracle dereferences each critical
citation's actual `target_index`, requires the matching unique bibliography
object and `bib_key`, and compares both endpoints without removing index fields.
