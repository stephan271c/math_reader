# arXiv Acquisition Core

This package defines the production-neutral arXiv boundary shared by application
imports and the offline research downloader. It canonicalizes paper identities,
constructs and validates artifact URLs, parses exact-version metadata, bounds
downloaded bytes, inspects source payload types, and exposes immutable acquisition
outcomes.

It does not perform HTTP requests, choose retries, translate failures into API
errors, persist documents, or emit observability events. The application owns
those concerns in `app.arxiv`; the historical corpus adapter owns its synchronous
transport and file layout in `research_pipeline.s01_ingest`.

## Structure

- `identifier.py`: strict modern and legacy arXiv ID parsing, canonical artifact
  URLs, exact-version pinning, and compatibility checks.
- `contracts.py`: artifact and source enums, typed error classes, resolved
  metadata, bounded transport results, optional source outcomes, and the complete
  acquired-document value.
- `acquisition.py`: sync/async bounded collectors, artifact URL policy, redirect
  identity validation, and Atom or abstract-page metadata parsing.
- `source_inspection.py`: bounded recognition of raw TeX, gzip, tar, gzip-tar,
  PDF, and unknown source responses.
- `__init__.py`: the supported facade for identity, acquisition contracts, and
  source inspection. Lower-level transport helpers remain module imports from
  `acquisition.py`.

Primary consumers are `app.arxiv.client.ArxivClient` and
`research_pipeline.s01_ingest.download_arxiv_papers.ResearchArxivClient`.
Persisted downloaded source outcomes are later consumed by TeX ingestion.

The separate research reader converts an exact-version renderer response to one
complete normalized Markdown snapshot. The application persists that immutable
snapshot under the exact version ID and serves bounded, one-indexed numbered-line
windows from it. Renderer fallback and converter details remain internal
provenance; repeated reads never depend on live renderer output.

## How it works

```text
submitted ID or allowed arXiv URL
    -> normalize_arxiv_identifier -> canonical ArxivIdentifier
    -> metadata request/redirect validation -> one exact resolved version
    -> exact PDF and optional source artifact URLs
    -> bounded collection by the owning transport adapter
    -> source inspection -> typed ArxivSourceFetch outcome
    -> application persistence or research corpus output
```

The transport adapters provide response bytes and redirect targets. This package
checks their size, identity, metadata coherence, and source format without knowing
about `httpx`, `requests`, FastAPI, SQLAlchemy, or the corpus filesystem.

## Usage

Application code should normally call `ArxivClient.acquire()` rather than compose
these helpers itself. A new transport adapter should:

1. normalize the submitted value once;
2. derive each URL with `artifact_url()` and validate every redirect;
3. collect response chunks with an explicit byte bound;
4. parse metadata into one exact `ResolvedArxivMetadata`;
5. inspect optional source bytes before constructing `ArxivSourceFetch.downloaded()`.

Use the package facade for common contracts. Import `artifact_url`,
`validate_artifact_url`, metadata parsers, and bounded collectors directly from
`doc_processing.arxiv.acquisition`.

Focused core contracts live under `tests/doc_processing/arxiv`; identity and
source-format coverage is also shared with `tests/app/arxiv` because the
application is the principal runtime consumer.

## Key invariants

- Canonical identifiers contain exactly one valid modern or allow-listed legacy
  identity and an optional positive version. Submitted artifact URLs are parsed
  for identity only; outbound URLs are reconstructed from the canonical value.
- PDF and source acquisition require an exact version. Unversioned metadata or
  abstract resolution may pin one exact version, but an exact request cannot
  change paper or version.
- Artifact targets must remain HTTPS on an allowed arXiv host, use the expected
  path and query shape, and contain the canonical bare identity. Credentials,
  ports, encoded paths, fragments, and cross-kind redirects are rejected.
- Metadata is accepted only when exactly one entry has a coherent base ID and
  version across its identity-bearing links. Abstract-page canonical, Open Graph,
  and citation identities must likewise agree.
- Byte limits apply while streaming, before a complete oversized response is
  retained. Gzip expansion and tar member inspection are separately bounded;
  malformed, truncated, or concatenated gzip data is rejected.
- Source inspection classifies likely content; it does not materialize or trust
  archive paths. Safe extraction remains the responsibility of
  `doc_processing.tex_source`.
- `ArxivSourceFetch` must be created through a named outcome factory. Downloaded
  outcomes require compilable TeX magic and carry bytes, size, and SHA-256;
  unavailable and transient outcomes carry a bounded diagnostic instead.
- `AcquiredArxivDocument` requires a PDF byte count matching its payload and a
  lowercase SHA-256-shaped digest, while source absence remains a valid outcome.
- Research reads require a canonical versioned ID. One successful full Markdown
  conversion is the stable source for every later line offset; incomplete or
  failed conversions are never persisted.
