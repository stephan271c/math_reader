# External source reading

`search_external_sources` discovers stored nLab, Stacks, and Wikipedia evidence.
Each tool result and resolved linked article supplies `source`, `reference`,
`file_path`, and a suggested zero-based `offset` for `read_file`. Discovery remains separate from
reading and citation: `reference` locates an article; an existing `source_ref`
supports the exact `[source:...]` answer citation syntax.

References use nLab canonical page names, Stacks canonical chapter keys or tags,
and Wikipedia canonical article names. Display titles and aliases are not reader
identities. Source keys are unique per collection. nLab also enforces unique
canonical page URLs in the database, because its mirror source keys are file
paths; page names resolve through those URLs. Stacks tags locate a containing
chapter, and every offset is chapter-relative. Discovery of a section therefore
returns its chapter reference with the section's document-relative offset.

The service loads current stored content on every read. Its internal offsets are
one-based; the virtual filesystem translates zero-based tool offsets and
continuations at the boundary. Updates may move line positions. No content hash
or encrypted read token is required. The service returns `source`, `title`,
unnumbered LF-normalized `text`, `next_offset`, and supported `source_ref`; the
filesystem middleware numbers the model-visible source lines. Artifacts retain
raw canonical spans, including original line endings. The internal default
window is 200 lines, capped at 2,000 and the shared output-size
bound. Continuation uses the last actually consumed line. Oversized first lines
include an explicit truncation marker; artifact canonical evidence covers only
the returned source prefix, excluding the marker and omitted text.

Reads preserve exact evidence spans and source-specific display Markdown in
external artifacts. nLab, Stacks, and Wikipedia share response-scoped `ext_...`
citation references, exact source spans, trusted canonical links, and the same
preview components. Older unlocated Wikipedia evidence remains displayable.
Empty or unavailable source
content is an availability error, and missing names or invalid positions return
corrective guidance. Execution authorization and current source settings remain
the chat tool boundary's responsibility.

Database definitions are updated in the existing baseline migration. Recreate
development databases through the repository's documented reset workflow when
adopting the new baseline; there is no historical reader-payload conversion.

## Bounded Wikipedia trial

To try real Wikipedia articles without the Kiwix archive, run from `backend`:

```sh
source .venv/bin/activate
uv run python -m scripts.external_sources.fetch_wikipedia_sample --limit 10
uv run python -m scripts.external_sources.fetch_wikipedia_sample --limit 100
```

The checked-in `scripts/external_sources/wikipedia_sample_titles.txt` selects 100 connected math
articles. The downloader requests HTML and revision metadata, caches compressed
HTML without downloading images, honors bounded rate-limit retries, and resumes
from cached articles. Use `--titles` and `--destination` to select another fixed
list or cache directory. The manifest admits at most 100 unique canonical pages;
failed fetches do not publish a partial selection. `report.json` records conversion
and chunk counts. To fetch newer revisions, use a new destination directory.

Set `EXTERNAL_SOURCE_WIKIPEDIA_SAMPLE_PATH` in the repository `.env` to the
absolute `.runtime/external_sources/wikipedia-sample` directory, restart the local
application, and enable Wikipedia in source settings. The worker then uses that
manifest through the ordinary Wikipedia synchronization pipeline, including
embeddings and PostgreSQL publication. A missing or corrupt configured sample
fails the job; it never falls back to downloading Kiwix. No sample code runs in
chat requests. Leave this setting unset for the full Kiwix import.

Treat the sample as the complete Wikipedia corpus in a development database:
ordinary reconciliation removes previously indexed Wikipedia articles absent
from the selected manifest. nLab and Stacks are unaffected. A sample checkpoint
depends on its manifest and exact HTML hashes, so resizing the sample triggers
reconciliation while repeated imports of the same snapshot reuse fresh rows.

This trial covers article conversion, local links, retrieval, line reading,
inline citations, previews, and restored evidence. Kiwix archive acquisition and
full-corpus performance remain separate checks.
