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

The existing `0001_current_schema` baseline includes the scheduling and ownership
fields for fresh databases. Its revision stays unchanged. The running development
database was updated directly in place, preserving documents, vectors, checkpoints,
due dates, and leases. An Alembic upgrade on an already stamped database does not
reapply edits to the baseline.

## Scheduling and recovery

The API lifespan owns an immediate due-source check and a recurring five-minute
check in both development and production. Due checks run directly in the API;
only admitted syncs enter the dedicated `math_reader.external_sources` queue.
Publication uses bounded broker connections outside the API event loop. A failed
check is logged and retried on later checks, and stopping or reloading the API
cancels its scheduler without invalidating healthy worker execution.

Each source keeps its own durable schedule. A successful upstream check or sync
normally moves the next check seven days forward. Reopening the app after a long
absence admits one current sync per overdue enabled source, without replaying
missed weekly dates. New sources, changed index fingerprints, and unfinished
projection repairs are checked independently of that weekly date. Disabling a
source retains indexed content and prevents further publication; re-enabling it
wakes the scheduler after the preference has committed.

Queued admissions and active execution have separate ownership. A queued token is
republished after ten minutes when necessary, with expiring messages and the same
token so duplicate deliveries cannot create another execution. Active workers
renew a **120-second execution lease every 20 seconds**, using a private thread,
event loop, and database connection independently of downloads, parsing, and
embedding. Renewal failures retry while the existing lease remains valid; token
or preference loss cancels immediately. Persistent database unavailability requests
cancellation before the last confirmed lease expires. No seven-hour task lease is
needed: the six-hour soft task limit and hard limit remain supported independently.

After worker death, the next due check recovers the source within **seven minutes**
of its last heartbeat (two-minute expiry plus at most five-minute polling), plus
the bounded dispatcher pass and any remaining workspace-operation settlement.
Queue publication uncertainty recovers using the same token within **15 minutes**
(ten-minute republication eligibility plus five-minute polling). These are
eligibility bounds, not corpus completion deadlines; the worker still processes
sources serially. Redis can retain expired envelopes while no worker consumes the
queue, but those copies cannot claim another execution after token rotation.

The Celery parent's warm-shutdown signal sets a prefork-shared flag. An execution
requests cancellation within one second, rolls back in-flight publication, joins
workspace operations, and records `interrupted` with immediate eligibility.
Launcher grace periods bound waiting; forced termination uses lease recovery.
Committed document IDs, chunks, and matching embeddings survive either path.

OS file locks fence mutable checkouts and archive caches. Git subprocesses inherit
the lock under an independent Python supervisor (default 300 seconds plus five
seconds to kill), which also terminates Git when the worker's liveness pipe closes.
A killed Python worker therefore cannot release another live Git process's fence.
The supervisor uses the standard library on Linux and macOS. Git commands pin the
source checkout explicitly, and clones stage before atomic promotion. Archive download and
hash loops check cancellation between chunks; a blocked upstream read has a
60-second socket timeout. Replacement waits for these fences before touching
shared files, and every publication and settlement also checks the current token
and enabled preference in its transaction. Do not remove lock files manually.

`last_successful_check_at` records only completed upstream checks. `next_run_at`
records attempt eligibility: normally seven days after success, six hours after
an actual sync failure, immediately after interruption or local projection repair.
Pending dependency repairs and changed per-source pipeline fingerprints can make
a source due before its weekly date, while retaining actual failure backoff.
Preference toggles preserve usable scheduling history. New columns on existing
rows start null; no historical success time is inferred. Legacy failed/stopped or
active rows with a completed checkpoint are conservatively marked for reconciliation,
since older incremental attempts could publish without setting that flag. A
pre-upgrade active lease is preserved until it settles or expires because an
upgrade/API reload does not prove that an old worker has died. The shorter bound
applies to new executions.

Every recovery selects one current immutable Git commit or verified archive. All
upstream attempts mark reconciliation incomplete before publication. Recovering
an interrupted incremental sync therefore enumerates the latest snapshot rather
than relying on a diff from the last completed version. It restores reverted
intermediate edits, removes partial additions, handles deletions/renames and
reference repairs, and skips expensive work whose stored input and pipeline still
match. Only complete reconciliation advances the completed checkpoint. Verified
archive candidates are content-addressed and may be reused after interruption.
Logs identify source, attempt, stage, result, and next eligible time; idle polls
produce no per-source log lines.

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
