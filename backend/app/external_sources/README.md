# External source reading

`external_source_search` discovers stored nLab, Stacks, and Wikipedia evidence.
Each result and resolved linked article supplies `source`, `reference`, and a
suggested one-based `offset` for `read_source`. Discovery remains separate from
reading and citation: `reference` locates an article; an existing `source_ref`
supports the exact `[source:...]` answer citation syntax.

References use nLab canonical page names, Stacks canonical chapter keys or tags,
and Wikipedia canonical article names. Display titles and aliases are not reader
identities. Source keys are unique per collection. nLab also enforces unique
canonical page URLs in the database, because its mirror source keys are file
paths; page names resolve through those URLs. Stacks tags locate a containing
chapter, and every offset is chapter-relative. Discovery of a section therefore
returns its chapter reference with the section's document-relative offset.

The service loads current stored content on every read. An update between calls
may move line positions; the caller can restart at 1 or seek to any valid line.
No content hash or encrypted read token is required. The model receives only
`source`, `title`, unnumbered LF-normalized `text`, `next_offset`, and supported
`source_ref`. Artifacts retain raw canonical spans, including original line endings.
The default window is 200 lines, capped at 2,000 and the shared output-size
bound. Continuation uses the last actually consumed line. Oversized first lines
include an explicit truncation marker; artifact canonical evidence covers only
the returned source prefix, excluding the marker and omitted text.

Reads preserve exact evidence spans and source-specific display Markdown in
external artifacts. nLab and Stacks retain existing citation support; Wikipedia
does not receive synthetic citation references. Empty or unavailable source
content is an availability error, and missing names or invalid positions return
corrective guidance. Execution authorization and current source settings remain
the chat tool boundary's responsibility.

Database definitions are updated in the existing baseline migration. Recreate
development databases through the repository's documented reset workflow when
adopting the new baseline; there is no historical reader-payload conversion.
